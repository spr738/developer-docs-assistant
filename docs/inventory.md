# Inventory reservations
Create a reservation with a unique request key and a product SKU. The inventory service decrements available stock in a transaction. A held reservation expires after its time to live. The expiry process returns stock once. Confirm a reservation before it expires to complete the purchase.
