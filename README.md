# manoVino

Render cron job "manoVino" (08:00 and 20:00 UTC): `node stock-refresh.mjs --apply`

1. **New products** (`new-products.mjs`): reads the store's item API (getmood connectors) and adds every active item
   that is not in `manoVino.products` yet, in the old sync's shape, with its English description (`description1`),
   embedding and category. Price and stock come from the product page. A row still on the retired `/shop/inactive/`
   address gets its live address back. Writes nothing when the API answers with fewer than 500 items or more than 60
   products are new (`--force-new` after checking).
2. **Stock and price** (`stock-refresh.mjs`): reads every shown product's page (JSON-LD is the stock truth).

The search module (dashboard-server) adds new rows by itself on its next catalog reload (within 12 h).

Env: `MONGO_URI`; `EXTERNAL_API_TOKEN` (or `MOOD_API_TOKEN`); `OPENAI_API_KEY` for the description/embedding/category
(without it products are still added); `MOOD_API_URL` overrides the API address.

Tests: `node --test`
