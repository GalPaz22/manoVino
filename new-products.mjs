// Mano Vino new products: the store's item API (getmood connectors) lists every item, active or not. An active item
// whose id is not in the products collection is added in the shape the old sync (server.js) wrote, with its English
// description, embedding and category. Its price and stock come from its own page (the API's IsActive is not stock).
// A row still pointing at the retired /shop/inactive/ address while the API gives it a live one gets that address back,
// so the stock refresh reads its page again (it skips inactive addresses).
//
// Runs before the stock refresh in the same job (stock-refresh.mjs). The search module adds new rows by itself on its
// next catalog reload (at most 12 h).
import { parse } from "node-html-parser";
import { readPage } from "./stock-refresh.mjs";

export const NEW_RULES = {
  minItems: 500,   // fewer items than this means the API answer is wrong
  maxNew: 60,      // more new products than this in one run is unusual: nothing is added (use --force after checking)
  timeoutMs: 120000,
};
const INACTIVE = /\/shop\/inactive(\/|$|\?)/i;
const text = (html) => parse(String(html || "")).textContent.trim();

const WINE_TYPES = { "לבן": "יין לבן", "אדום": "יין אדום", "רוזה": "יין רוזה", "כתום": "יין כתום", "מבעבע": "יין מבעבע" };
const WINES = ["יין אדום", "יין לבן", "יין מבעבע", "יין רוזה", "יין כתום"];
const SUBCATEGORY = /(סאקה|בירות|ברנדי|קוניאק|וויסקי|אפירטיף|דג׳יסטיף|קוקטייל|מארז|ליקר|סיידר|ארגז|מזקל|גלויה)/g;

/** An API item as a products row, the way server.js wrote it (stock and price are set from the page afterwards). */
export function itemToRow(source, now = new Date()) {
  const { Name, ItemUrl, Price, ...item } = source;
  const row = { ...item, name: Name, url: ItemUrl, price: Price, seo: item.SEOData };
  row.image = item.ItemGallery?.GalleryPhotos?.[0]?.FileUrl ?? null;

  row.specialSales = (Array.isArray(item.Offers) ? item.Offers : []).filter((offer) => {
    if (!offer || !(offer.Active === true || offer.active === true)) return false;
    const start = offer.StartDate || offer.startDate, end = offer.EndDate || offer.endDate;
    return !(start && end) || (new Date(start) <= now && new Date(end) >= now);
  }).map((offer) => ({ name: offer.Name || offer.name || null, fileUrl: offer.LabelImage?.FileUrl || null }))
    .filter((offer) => offer.fileUrl !== null);

  let fields = "";
  for (const f of Array.isArray(item.CustomFields) ? item.CustomFields : []) {
    if (f.Name && f.ItemValue && f.ItemValue.trim() !== "") fields += `\n${f.Name}: ${f.ItemValue.trim() === "1" ? "ממליץ" : f.ItemValue.trim()}`;
  }

  row.type = [];
  row.onSale = false;
  const groups = {}, fromCollections = [];
  for (const col of Array.isArray(item.Collections) ? item.Collections : []) {
    if (col.GroupName && col.Name) (groups[col.GroupName] ??= []).push(col.Name);
    if (col.GroupName === "כשרות" && col.Name === "כשר") row.type.push("כשר");
    if (col.GroupName === "מבצעים") { row.type.push("מבצע"); row.onSale = true; }
    if (col.GroupName === "מידת יובש") row.type.push(col.Name);
    if (col.GroupName?.includes("מבעבע") || col.Name?.includes("מבעבע")) fromCollections.push("יין מבעבע");
  }
  const collections = Object.entries(groups).map(([g, names]) => `\n${g}: ${names.join(", ")}`).join("");
  row.description = text(text(item.Description) + fields + collections);

  let category = [];
  if (groups["סוג יין"]) category.push(WINE_TYPES[groups["סוג יין"][0]] || "יין", "יין");
  const sub = item.Category?.SubCategory?.Name?.match(SUBCATEGORY);
  if (sub?.length) category = [...new Set(sub)];
  category = [...new Set([...category, ...fromCollections])];
  if (category.some((c) => WINES.includes(c)) && !category.includes("יין")) category.push("יין");
  if (category.length) row.category = category;

  if ([42, 45, 59, 85].includes(Number(row.price))) { row.onSale = true; if (!row.type.includes("מבצע")) row.type.push("מבצע"); }
  return { ...row, id: item.ItemID, notInStore: false, updatedAt: now };
}

/** What a run would do: rows to add (active, live address, unknown id) and rows whose live address is back. */
export function planNew(items, rows) {
  const byId = new Map(rows.map((r) => [String(r.id), r]));
  const add = [], readdress = [];
  for (const item of items) {
    if (!item?.ItemID || !item.IsActive || !item.ItemUrl || INACTIVE.test(item.ItemUrl)) continue;
    const row = byId.get(String(item.ItemID));
    if (!row) add.push(item);
    else if (INACTIVE.test(row.url || "") && row.url !== item.ItemUrl) readdress.push({ row, url: item.ItemUrl });
  }
  return { add, readdress };
}

async function openai(path, body, { fetchImpl, key }) {
  const res = await fetchImpl(`https://api.openai.com/v1/${path}`, {
    method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
    body: JSON.stringify(body), signal: AbortSignal.timeout(60000),
  });
  if (!res.ok) throw new Error(`OpenAI ${path} HTTP ${res.status}`);
  return res.json();
}

/** English description, embedding and (when the rules gave none) a category, as server.js added them. */
export async function enrich(row, { fetchImpl = fetch, key = process.env.OPENAI_API_KEY } = {}) {
  if (!key || !row.description) return {};
  const chat = async (model, content) => (await openai("chat/completions", { model, messages: [{ role: "user", content }] },
    { fetchImpl, key })).choices?.[0]?.message?.content?.trim() || "";
  const english = await chat("gpt-4o-mini", `Translate the following text to English. answer only with the translated text:\n\n${row.description}`);
  if (!english) return {};
  const out = { description1: english };
  out.embedding = (await openai("embeddings", { model: "text-embedding-3-large", input: english }, { fetchImpl, key })).data?.[0]?.embedding;
  if (!out.embedding) delete out.embedding;
  if (!row.category?.length) {
    const c = await chat("gpt-4o", `Based on the following description, determine which category it belongs to from the list:
"יין לבן, יין אדום, יין רוזה, יין מבעבע, ליקר, וויסקי, וודקה, טקילה, מזקל, קוניאק, בירה, קוקטייל, רום, גין, סאקה, אפריטיף, דג׳יסטיף, ביטר, מארז, גלויה".
Answer ONLY with the category name, nothing else! If none fit, return "None" (exactly).

Description: ${english}
Product name: ${row.name}`);
    if (c && c !== "None") out.category = WINES.includes(c) ? [c, "יין"] : [c];
  }
  return out;
}

export async function fetchItems({ fetchImpl = fetch, url = process.env.MOOD_API_URL || "https://connectors.getmood.io/semantix/api/GetManoVinoItems",
  token = process.env.MOOD_API_TOKEN || process.env.EXTERNAL_API_TOKEN, rules = NEW_RULES } = {}) {
  if (!token) throw new Error("no API token (MOOD_API_TOKEN or EXTERNAL_API_TOKEN)");
  const res = await fetchImpl(url, { headers: { Authorization: token }, signal: AbortSignal.timeout(rules.timeoutMs) });
  if (!res.ok) throw new Error(`item API HTTP ${res.status}`);
  const body = await res.json();
  if (!body?.Success || !Array.isArray(body.Items)) throw new Error(`item API: ${body?.Message || "no Items"}`);
  return body.Items;
}

/** One pass. Returns a summary; `aborted` says why nothing was written. */
export async function addNewProducts(collection, { apply = false, force = false, now = new Date(), rules = NEW_RULES,
  items, fetchImpl = fetch, readPageImpl = readPage, enrichImpl = enrich, log = console } = {}) {
  items ??= await fetchItems({ fetchImpl, rules });
  const summary = { apply, items: items.length, active: items.filter((i) => i?.IsActive).length, added: [], readdressed: 0, skipped: [] };
  if (items.length < rules.minItems) return { ...summary, aborted: `only ${items.length} items from the API` };
  const rows = await collection.find({}, { projection: { id: 1, url: 1 } }).toArray();
  const { add, readdress } = planNew(items, rows);
  summary.readdressed = readdress.length;
  if (!force && add.length > rules.maxNew) return { ...summary, new: add.length, aborted: `${add.length} new products, more than a normal run (use --force after checking)` };

  for (const item of add) {
    const row = itemToRow(item, now);
    const page = await readPageImpl(row.url);
    // A page that answers for another product (a redirect) or not at all waits for the next run.
    if (page.kind !== "product" || (page.id !== null && page.id !== String(row.id))) { summary.skipped.push({ id: row.id, page: page.kind }); continue; }
    const stock = page.inStock ? "instock" : "outofstock";
    Object.assign(row, { price: page.price, stockStatus: stock, stock_status: stock, lastSeenAt: now });
    try { Object.assign(row, await enrichImpl(row)); } catch (e) { log.log(`  enrich ${row.id} failed: ${e.message}`); }
    summary.added.push({ id: row.id, name: row.name, stock, price: row.price, embedding: Array.isArray(row.embedding) });
    if (apply) await collection.updateOne({ id: row.id }, { $setOnInsert: row }, { upsert: true });
  }
  if (apply && readdress.length) {
    await collection.bulkWrite(readdress.map(({ row, url }) => ({ updateOne: { filter: { _id: row._id }, update: { $set: { url, updatedAt: now } } } })), { ordered: false });
  }
  return summary;
}
