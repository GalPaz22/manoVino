import test from "node:test";
import assert from "node:assert/strict";
import { parseProduct, parseListing, readListing, readPage, planRow, refresh, RULES } from "./stock-refresh.mjs";

const page = (id, availability = "InStock", price = 100) => `<html><script type="application/ld+json">${JSON.stringify({
  "@type": "Product", offers: { price, availability: `https://schema.org/${availability}`, url: `https://x/shop/?ItemID=${id}` },
})}</script></html>`;
const response = (body, { status = 200, url = "https://x/shop/" } = {}) => ({ status, ok: status < 400, url, text: async () => body });
const quiet = { wait: async () => {}, log: { log() {} } };
const rules = { ...RULES, minRows: 2, concurrency: 1 };

test("the page's availability and price are read; a page without them is not an answer", () => {
  assert.deepEqual(parseProduct(page(7, "OutOfStock", 258)), { price: 258, inStock: false, id: "7" });
  assert.equal(parseProduct(page(7, "LimitedAvailability")).inStock, true);
  assert.equal(parseProduct(page(7, "InStock", 0)), null);
  assert.equal(parseProduct("<html>category</html>"), null);
  assert.equal(parseProduct('<script type="application/ld+json">{broken</script>'), null);
});

test("a redirect to the inactive page or a 404 is a removed product; a rate limit is retried", async () => {
  assert.equal((await readPage("u", { fetchImpl: async () => response("", { url: "https://x/shop/inactive" }) })).kind, "inactive");
  assert.equal((await readPage("u", { fetchImpl: async () => response("", { status: 404 }) })).kind, "inactive");
  let calls = 0;
  const limited = await readPage("u", { ...quiet, fetchImpl: async () => (++calls < 3 ? response("", { status: 429 }) : response(page(1))) });
  assert.equal(limited.kind, "product");
  assert.equal(calls, 3);
  assert.equal((await readPage("u", { ...quiet, fetchImpl: async () => response("", { status: 500 }) })).kind, "error");
});

const now = new Date("2026-11-26T12:00:00Z");
const row = (id, extra) => ({ _id: `m${id}`, id, url: `https://x/shop/?ItemID=${id}`, price: 100, stockStatus: "instock", stock_status: "instock", ...extra });
const product = (id, extra) => ({ kind: "product", price: 100, inStock: true, id: String(id), ...extra });
const plan = (r, reading, shownIds = new Set()) => planRow(r, reading, { shownIds, now });

test("what changes on a row", () => {
  assert.deepEqual(plan(row(1), product(1)).set, { lastSeenAt: now }, "unchanged: only stamped as seen");
  const sold = plan(row(1), product(1, { inStock: false, price: 90 }));
  assert.deepEqual(sold.set, { stockStatus: "outofstock", stock_status: "outofstock", price: 90, lastSeenAt: now, updatedAt: now });
  assert.equal(sold.flip, true);
  assert.equal(plan(row(1), product(2, { inStock: false })), null, "another product's page");
  assert.equal(plan(row(1), { kind: "unreadable" }), null);
  assert.equal(plan(row(1), { kind: "error" }), null);
  assert.equal(plan(row(1), { kind: "inactive" }).set.stockStatus, "outofstock");
  assert.equal(plan(row(1), { kind: "inactive" }).set.hidden, undefined, "never hidden automatically");
});

test("a removed product whose own page is back returns to search", () => {
  const removed = row(3, { hidden: true, hiddenReason: "removed-from-site", stockStatus: "outofstock", stock_status: "outofstock" });
  const back = plan(removed, product(3));
  assert.equal(back.set.hidden, false);
  assert.deepEqual(back.unset, { hiddenReason: "" });
  assert.equal(back.returned, true);
  assert.equal(plan(removed, product(3, { id: null })), null, "needs the page to name this product");
  assert.equal(plan(removed, product(3), new Set(["3"])), null, "not beside a shown duplicate");
  assert.equal(plan(removed, { kind: "inactive" }), null);
});

function catalog(rows) {
  const writes = [];
  return { writes, find: () => ({ toArray: async () => rows }), bulkWrite: async (ops) => { writes.push(...ops); return { matchedCount: ops.length }; } };
}
const site = (answers) => async (url) => answers[url.match(/ItemID=(\d+)/)[1]]();
const many = Array.from({ length: 20 }, (_, i) => row(i + 1));
const answers = (build) => Object.fromEntries(many.map((r) => [r.id, () => response(build(r.id))]));

test("a dry run writes nothing; apply writes each planned row", async () => {
  const col = catalog(many);
  const fetchImpl = site(answers((id) => page(id, id === 1 ? "OutOfStock" : "InStock")));
  const dry = await refresh(col, { ...quiet, rules, fetchImpl, now });
  assert.equal(dry.nowOutOfStock, 1);
  assert.equal(col.writes.length, 0);
  const done = await refresh(col, { ...quiet, rules, fetchImpl, now, apply: true });
  assert.equal(done.written, 20);
  assert.equal(col.writes[0].updateOne.update.$set.stockStatus, "outofstock");
});

test("a site that suddenly says everything is sold out writes nothing", async () => {
  const col = catalog(many);
  const fetchImpl = site(answers((id) => page(id, "OutOfStock")));
  const result = await refresh(col, { ...quiet, rules, fetchImpl, apply: true });
  assert.match(result.aborted, /would change stock/);
  assert.equal(col.writes.length, 0);
  assert.equal((await refresh(col, { ...quiet, rules, fetchImpl, apply: true, force: true })).written, 20);
});

test("a site that does not answer writes nothing, forced or not", async () => {
  const col = catalog(many);
  const fetchImpl = site(answers(() => "<html>maintenance</html>"));
  const result = await refresh(col, { ...quiet, rules, fetchImpl, apply: true, force: true });
  assert.match(result.aborted, /gave an answer/);
  assert.equal(col.writes.length, 0);
});

test("an almost empty catalog read stops the run", async () => {
  assert.match((await refresh(catalog([row(1)]), { ...quiet, rules })).aborted, /only 1/);
});

const card = (id, { price = 100, buy = true, max = "10" } = {}) => `<div class="catalogItemBox ecommerceItemBox" data-max="${max}" item-id="${id}">
  <h3 class="itemTitle"> יין ${id} </h3><span class="finalPrice" data-price="${price}" data-prices="${price}"> ${price} </span>
  ${buy ? `<button onclick="addToCart(&#39;${id}&#39;,&#39;166&#39;)">הוספה לסל</button>` : '<div class="soldOut">אזל מהמלאי</div>'}</div>`;
const shopSite = (cards, pages = {}) => async (url) => {
  const n = url.match(/pageNum=(\d+)/)?.[1];
  if (n) return response(n === "1" ? cards.join("") : "");
  return (pages[url.match(/ItemID=(\d+)/)?.[1]] || (() => response("<html>category</html>")))();
};

test("listing cards give id, final price and whether they can be bought", () => {
  assert.deepEqual(parseListing(card(5, { price: 78 }) + card(6, { buy: false }) + card(7, { max: "0" })),
    [{ id: "5", price: 78, inStock: true, name: "יין 5" }, { id: "6", price: 100, inStock: false, name: "יין 6" }, { id: "7", price: 100, inStock: false, name: "יין 7" }]);
});

test("the listing is read page by page and is null when it cannot be read", async () => {
  const listing = await readListing({ ...quiet, rules, fetchImpl: shopSite(many.map((r) => card(r.id))) });
  assert.equal(listing.size, 20);
  assert.equal(await readListing({ ...quiet, rules, fetchImpl: async () => response("", { status: 503 }) }), null);
  assert.equal(await readListing({ ...quiet, rules, fetchImpl: shopSite([card(1)]) }), null, "too few products");
});

test("with the listing: inactive URLs and unreadable pages are refreshed, unlisted rows go out of stock", async () => {
  const rows = [
    ...many,
    row(68709, { url: "https://x/shop/inactive/checkout/?ItemID=68709", price: 78 }), // retired, the store lists it sold out
    row(88565, { url: "https://x/shop/inactive/?ItemID=88565", price: 198 }),         // listed under inactive, still sold
    row(141454, { url: "https://x/shop/wines/france/slug", price: 119 }),             // page without JSON-LD
    row(60093, { url: "https://x/shop/boxes/?ItemID=60093" }),                       // not listed, page is the shop
    row(50735, { hidden: true, hiddenReason: "retired-not-on-site", stockStatus: "outofstock" }), // back on the store
    row(68708, { hidden: true, hiddenReason: "duplicate", stockStatus: "outofstock" }),           // stays hidden
  ];
  const cards = [...many.map((r) => card(r.id)), card(68709, { price: 78, buy: false }), card(88565, { price: 198 }),
    card(141454, { price: 129 }), card(50735, { price: 49 }), card(68708)];
  const col = catalog(rows);
  const result = await refresh(col, { ...quiet, rules, fetchImpl: shopSite(cards), now, apply: true, force: true });
  assert.equal(result.listing, 25);
  const set = (id) => col.writes.find((w) => w.updateOne.filter._id === `m${id}`)?.updateOne.update.$set;
  assert.equal(set(68709).stockStatus, "outofstock");
  assert.deepEqual(set(88565), { lastSeenAt: now });
  assert.equal(set(141454).price, 129);
  assert.equal(set(60093).stockStatus, "outofstock");
  assert.equal(set(60093).hidden, undefined, "never hidden automatically");
  assert.equal(set(50735).hidden, false);
  assert.equal(set(68708), undefined);
});
