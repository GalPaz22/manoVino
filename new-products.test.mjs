import test from "node:test";
import assert from "node:assert/strict";
import { itemToRow, planNew, addNewProducts, NEW_RULES } from "./new-products.mjs";

const item = (id, extra = {}) => ({
  ItemID: id, Name: `יין ${id}`, Price: 99, IsActive: true, ItemUrl: `https://x/shop/wines/france/?ItemID=${id}`,
  Description: "<p>יין לבן</p>", Category: { SubCategory: { Name: "צרפת" } },
  Collections: [{ GroupName: "סוג יין", Name: "לבן" }, { GroupName: "מידת יובש", Name: "יבש" }, { GroupName: "כשרות", Name: "כשר" }],
  CustomFields: [{ Name: "נפח", ItemValue: "750 מ\"ל" }], ItemGallery: { GalleryPhotos: [{ FileUrl: "https://img/1.png" }] }, ...extra,
});
const now = new Date("2026-12-10T08:00:00Z");

test("an API item becomes a row in the old sync's shape", () => {
  const row = itemToRow(item(5), now);
  assert.equal(row.id, 5);
  assert.equal(row.name, "יין 5");
  assert.equal(row.image, "https://img/1.png");
  assert.deepEqual(row.category, ["יין לבן", "יין"]);
  assert.deepEqual(row.type, ["יבש", "כשר"]);
  assert.match(row.description, /^יין לבן\nנפח: 750 מ"ל\nסוג יין: לבן/);
  assert.equal(row.notInStore, false);
  assert.equal(row.Name, undefined);
  assert.deepEqual(itemToRow(item(6, { Category: { SubCategory: { Name: "וויסקי סקוטי" } }, Collections: [] }), now).category, ["וויסקי"]);
  assert.equal(itemToRow(item(7, { Price: 59 }), now).onSale, true);
});

test("only active items with a live address are new; a row stuck on the inactive address gets the live one", () => {
  const items = [item(1), item(2), item(3, { IsActive: false }), item(4, { ItemUrl: "https://x/shop/inactive/?ItemID=4" }), item(9)];
  const rows = [{ id: 1, url: "https://x/a" }, { _id: "r9", id: 9, url: "https://x/shop/inactive/?ItemID=9" }];
  const { add, readdress } = planNew(items, rows);
  assert.deepEqual(add.map((i) => i.ItemID), [2]);
  assert.deepEqual(readdress.map((r) => [r.row.id, r.url]), [[9, item(9).ItemUrl]]);
});

function fakeCollection(rows) {
  const writes = [];
  return { writes, find: () => ({ toArray: async () => rows }),
    updateOne: async (...a) => { writes.push(["updateOne", ...a]); }, bulkWrite: async (ops) => { writes.push(["bulkWrite", ops]); } };
}
const many = (n) => Array.from({ length: n }, (_, i) => item(1000 + i));
const rules = { ...NEW_RULES, minItems: 3, maxNew: 2 };

test("a new product takes price and stock from its page; a page for another product waits", async () => {
  const col = fakeCollection([{ id: 1000, url: "u" }]);
  const pages = { 1001: { kind: "product", id: "1001", price: 120, inStock: false }, 1002: { kind: "product", id: "77", price: 1, inStock: true } };
  const s = await addNewProducts(col, { apply: true, now, rules, items: many(3),
    readPageImpl: async (url) => pages[url.match(/ItemID=(\d+)/)[1]], enrichImpl: async () => ({ description1: "white wine" }) });
  assert.deepEqual(s.added.map((a) => [a.id, a.stock, a.price]), [[1001, "outofstock", 120]]);
  assert.deepEqual(s.skipped, [{ id: 1002, page: "product" }]);
  const [, filter, update, options] = col.writes[0];
  assert.deepEqual(filter, { id: 1001 });
  assert.equal(update.$setOnInsert.description1, "white wine");
  assert.equal(update.$setOnInsert.stock_status, "outofstock");
  assert.deepEqual(options, { upsert: true });
});

test("a short API answer or an unusual number of new products writes nothing; a dry run never writes", async () => {
  const page = async () => ({ kind: "product", id: null, price: 10, inStock: true });
  let col = fakeCollection([]);
  assert.match((await addNewProducts(col, { apply: true, rules, items: many(2), readPageImpl: page })).aborted, /only 2 items/);
  assert.match((await addNewProducts(col, { apply: true, rules, items: many(4), readPageImpl: page })).aborted, /4 new products/);
  assert.equal(col.writes.length, 0);
  const s = await addNewProducts(col, { rules: { ...rules, maxNew: 10 }, items: many(4), readPageImpl: page, enrichImpl: async () => ({}) });
  assert.equal(s.added.length, 4);
  assert.equal(col.writes.length, 0);
});
