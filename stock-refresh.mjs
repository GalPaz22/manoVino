// Mano Vino stock and price refresh: one pass, then exits (a Render cron job).
//
// The store's own shop listing (/shop?pageNum=N, every product the store sells, about 30 pages) is the first source:
// each card carries the id, the final price and an add-to-cart button only when it can be bought. A row that is not on
// the listing is read from its product page, whose schema.org JSON-LD says what the shopper sees ("SOLD OUT" =
// OutOfStock); when the listing was read in full and the page gives no answer either, the product is no longer sold.
// The listing also covers what pages cannot: rows whose URL sits under /shop/inactive/ although the store still lists
// them, and pages without JSON-LD (slug URLs, wine boxes). Before 12.12.2026 those were never refreshed, so a retired
// "Carpineto Chianti Classico" stayed in stock at ₪78 beside the real one at ₪85.
// The item API's IsActive is not stock — it stays true for sold-out wines (224 of them on 26.11.2026) — so it is not used.
//
//   node stock-refresh.mjs            dry run: reads the pages and prints what would change
//   node stock-refresh.mjs --apply    writes it
//   --force                           writes even when more rows change than a normal run (after a long gap)
//   --force-new                       adds new products even when there are more than a normal run
//   --no-new                          skips the new-products step
//
// First adds the store's new products (new-products.mjs, from the item API). Then the refresh, which writes only price,
// stockStatus/stock_status, lastSeenAt, updatedAt (on a change), and un-hides a product that was hidden as
// 'removed-from-site' or 'retired-not-on-site' once the store sells it again. Neither step deletes or hides products.
import { MongoClient } from "mongodb";
import { pathToFileURL } from "node:url";
import { addNewProducts } from "./new-products.mjs";

export const RULES = {
  concurrency: 3,
  pauseMs: 200,
  attempts: 3,
  timeoutMs: 20000,
  minRows: 100,        // fewer rows than this means the catalog read is wrong
  minReadable: 0.85,   // share of shown products whose page gave a clear answer
  maxFlips: 0.15,      // share of shown products allowed to change stock in one run
  listingPages: 60,    // most listing pages read (the store had 29 on 12.12.2026)
};

const SHOP = "https://www.manovino.co.il/shop";
// Hidden because the store stopped selling them, so they come back when it sells them again. Rows hidden for another
// reason ("duplicate": an old copy of a product the store sells under a newer id) never return by themselves.
const RETURNABLE = new Set(["removed-from-site", "retired-not-on-site"]);

const INACTIVE = /\/shop\/inactive(\/|$|\?)/i;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** What a product page's HTML says, or null when it carries no product with a price and availability. */
export function parseProduct(html) {
  for (const [, body] of String(html).matchAll(/<script[^>]*application\/ld\+json[^>]*>([\s\S]*?)<\/script>/g)) {
    let json;
    try { json = JSON.parse(body); } catch { continue; }
    for (const node of [].concat(json, json?.["@graph"] || [])) {
      if (node?.["@type"] !== "Product") continue;
      const offer = [].concat(node.offers || [])[0];
      const price = Number(offer?.price);
      if (!offer?.availability || !(price > 0)) continue;
      return {
        price,
        inStock: /\/(InStock|LimitedAvailability)$/i.test(offer.availability),
        id: String(offer.url || "").match(/ItemID=(\d+)/)?.[1] ?? null,
      };
    }
  }
  return null;
}

/** {kind: 'product', price, inStock, id} | {kind: 'inactive'} | {kind: 'unreadable'} | {kind: 'error', error} */
export async function readPage(url, { fetchImpl = fetch, rules = RULES, wait = sleep } = {}) {
  for (let attempt = 1; ; attempt++) {
    try {
      const res = await fetchImpl(url, { headers: { "User-Agent": "Mozilla/5.0 (compatible; stock-check)" },
        redirect: "follow", signal: AbortSignal.timeout(rules.timeoutMs) });
      if (res.status === 404 || res.status === 410 || INACTIVE.test(res.url || "")) return { kind: "inactive" };
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const product = parseProduct(await res.text());
      return product ? { kind: "product", ...product } : { kind: "unreadable" };
    } catch (error) {
      if (attempt >= rules.attempts) return { kind: "error", error: String(error.message || error) };
      await wait(1500 * attempt ** 2); // also what a rate limit (429) needs
    }
  }
}

const unescape = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");

/** The cards of one listing page: [{id, price, inStock, name}]. */
export function parseListing(html) {
  return String(html).split('class="catalogItemBox ').slice(1).map((card) => {
    const id = card.match(/item-id="(\d+)"/)?.[1];
    const price = Number(card.match(/class="finalPrice" data-price="([\d.]+)"/)?.[1]);
    const max = card.match(/data-max="(-?\d*)"/)?.[1];
    const inStock = /addToCart\(/.test(card) && max !== "0";
    const name = unescape(card.match(/class="itemTitle">\s*([\s\S]*?)\s*<\/h3>/)?.[1] || "");
    return id && price > 0 ? { id, price, inStock, name } : null;
  }).filter(Boolean);
}

/** Map id -> {kind: 'product', ...} of every product the store lists, or null when the listing could not be read. */
export async function readListing({ fetchImpl = fetch, rules = RULES, wait = sleep, base = SHOP } = {}) {
  const found = new Map();
  try {
    for (let page = 1; page <= rules.listingPages; page++) {
      let html;
      for (let attempt = 1; ; attempt++) {
        try {
          const res = await fetchImpl(`${base}?pageNum=${page}`, { headers: { "User-Agent": "Mozilla/5.0 (compatible; stock-check)" },
            redirect: "follow", signal: AbortSignal.timeout(rules.timeoutMs) });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          html = await res.text();
          break;
        } catch (error) {
          if (attempt >= rules.attempts) throw error;
          await wait(1500 * attempt ** 2);
        }
      }
      const cards = parseListing(html);
      const before = found.size;
      for (const card of cards) found.set(card.id, { kind: "product", price: card.price, inStock: card.inStock, id: card.id });
      if (!cards.length || found.size === before) return found.size >= rules.minRows ? found : null; // past the last page
      await wait(rules.pauseMs);
    }
  } catch {
    return null;
  }
  return null; // more pages than expected: not trusted
}

const stockOf = (row) => String(row.stockStatus || row.stock_status || "").toLowerCase().replace("_", "");

/**
 * The write for one row, or null to leave it alone. `shownIds` are the ids already shown, so a hidden duplicate of a
 * shown product is never brought back next to it.
 */
export function planRow(row, reading, { shownIds, now }) {
  const hidden = row.hidden === true;
  if (reading.kind === "inactive") {
    if (hidden || stockOf(row) === "outofstock") return null;
    return { set: { stockStatus: "outofstock", stock_status: "outofstock", updatedAt: now }, flip: true };
  }
  if (reading.kind !== "product") return null;
  // A retired product may redirect to another one: its answer says nothing about this row.
  if (reading.id !== null ? reading.id !== String(row.id) : hidden) return null;
  if (hidden && shownIds.has(String(row.id))) return null;
  const stock = reading.inStock ? "instock" : "outofstock";
  const changes = {};
  const flip = stockOf(row) !== stock;
  if (flip || row.stockStatus !== stock) Object.assign(changes, { stockStatus: stock, stock_status: stock });
  if (Number(row.price) !== reading.price) changes.price = reading.price;
  if (hidden) changes.hidden = false;
  const changed = Object.keys(changes).length > 0;
  return {
    set: { ...changes, lastSeenAt: now, ...(changed ? { updatedAt: now } : {}) },
    ...(hidden ? { unset: { hiddenReason: "" }, returned: true } : {}),
    flip: flip && !hidden,
    price: "price" in changes,
  };
}

async function readAll(rows, options) {
  const { rules, wait = sleep, log } = options;
  const readings = new Array(rows.length);
  let next = 0, done = 0;
  await Promise.all(Array.from({ length: rules.concurrency }, async () => {
    while (next < rows.length) {
      const i = next++;
      readings[i] = await readPage(rows[i].url, options);
      if (++done % 200 === 0) log.log(`  ${done}/${rows.length}`);
      await wait(rules.pauseMs);
    }
  }));
  return readings;
}

/** One pass. Returns a summary; `aborted` says why nothing was written. */
export async function refresh(collection, { apply = false, force = false, now = new Date(), rules = RULES,
  fetchImpl = fetch, wait = sleep, log = console } = {}) {
  const all = await collection.find(
    { notInStore: { $ne: true }, url: { $type: "string" } },
    { projection: { id: 1, url: 1, price: 1, stockStatus: 1, stock_status: 1, hidden: 1, hiddenReason: 1 } },
  ).toArray();
  const visible = all.filter((r) => r.hidden !== true).length;
  if (visible < rules.minRows) return { aborted: `only ${visible} shown products in the catalog` };
  const listing = await readListing({ fetchImpl, rules, wait });
  // With the listing, shown rows under /shop/inactive/ are checked too: the store lists some of them, and the rest must
  // not stay in stock. Without it they are left as they were (their pages always redirect to inactive).
  const listed = (r) => listing?.has(String(r.id));
  const shown = all.filter((r) => r.hidden !== true && (listing || !INACTIVE.test(r.url)));
  // Products hidden because their page was gone are checked too, so one that returns to the site returns to search.
  const removed = all.filter((r) => r.hidden === true && RETURNABLE.has(r.hiddenReason) && (listed(r) || !INACTIVE.test(r.url)));
  if (shown.length < rules.minRows) return { aborted: `only ${shown.length} shown products in the catalog` };

  const rows = [...shown, ...removed];
  const unlisted = rows.filter((r) => !listed(r));
  const pageReadings = await readAll(unlisted, { rules, fetchImpl, wait, log });
  const byRow = new Map(unlisted.map((r, i) => [r, pageReadings[i]]));
  const readings = rows.map((r) => {
    if (listed(r)) return listing.get(String(r.id));
    const reading = byRow.get(r);
    // The full listing does not have it and its page names no product of its own: the store no longer sells it.
    if (listing && reading.kind !== "error" && !(reading.kind === "product" && reading.id === String(r.id))) return { kind: "inactive" };
    return reading;
  });
  const shownIds = new Set(shown.map((r) => String(r.id)));
  const plans = [];
  rows.forEach((row, i) => {
    const plan = planRow(row, readings[i], { shownIds, now });
    if (!plan) return;
    if (plan.returned) shownIds.add(String(row.id));
    plans.push({ row, plan });
  });

  const kinds = (list, offset) => list.reduce((m, _, i) => { const k = readings[offset + i].kind; m[k] = (m[k] || 0) + 1; return m; }, {});
  const shownKinds = kinds(shown, 0);
  const readable = ((shownKinds.product || 0) + (shownKinds.inactive || 0)) / shown.length;
  const flips = plans.filter((p) => p.plan.flip);
  const summary = {
    apply, listing: listing ? listing.size : null, shown: shown.length, removed: removed.length, pages: shownKinds, removedPages: kinds(removed, shown.length),
    nowInStock: flips.filter((p) => p.plan.set.stockStatus === "instock").length,
    nowOutOfStock: flips.filter((p) => p.plan.set.stockStatus === "outofstock").length,
    priceChanges: plans.filter((p) => p.plan.price).length,
    returned: plans.filter((p) => p.plan.returned).length,
    written: 0,
  };
  if (readable < rules.minReadable) return { ...summary, aborted: `only ${Math.round(readable * 100)}% of the pages gave an answer` };
  if (!force && flips.length > shown.length * rules.maxFlips) {
    return { ...summary, aborted: `${flips.length} products would change stock, more than a normal run (use --force after checking)` };
  }
  if (!apply) return summary;
  const writes = plans.map(({ row, plan }) => ({ updateOne: {
    filter: { _id: row._id },
    update: { $set: plan.set, ...(plan.unset ? { $unset: plan.unset } : {}) },
  } }));
  for (let i = 0; i < writes.length; i += 500) {
    summary.written += (await collection.bulkWrite(writes.slice(i, i + 500), { ordered: false })).matchedCount;
  }
  return summary;
}

async function main() {
  const uri = process.env.MONGO_URI || process.env.MONGODB_URI;
  if (!uri) throw new Error("MONGO_URI is not set");
  const client = await new MongoClient(uri).connect();
  const apply = process.argv.includes("--apply"), force = process.argv.includes("--force");
  try {
    const collection = client.db("manoVino").collection("products");
    // New products first, so this run's stock refresh already covers them. A failure here never stops the refresh.
    if (!process.argv.includes("--no-new")) {
      try {
        const added = await addNewProducts(collection, { apply, force: process.argv.includes("--force-new") });
        console.log(`[NEW] ${JSON.stringify(added)}`);
        if (added.aborted) process.exitCode = 1;
      } catch (error) {
        console.error(`[NEW] failed: ${error.message}`);
        process.exitCode = 1;
      }
    }
    const summary = await refresh(collection, { apply, force });
    console.log(`[STOCK] ${JSON.stringify(summary)}`);
    if (summary.aborted) process.exitCode = 1; // shows as a failed run
  } finally {
    await client.close();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((error) => {
    console.error(`[STOCK] failed: ${error.message}`);
    process.exitCode = 1;
  });
}
