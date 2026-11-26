import test from "node:test";
import assert from "node:assert/strict";
import { parseProduct, readPage, planRow, refresh, RULES } from "./stock-refresh.mjs";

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
