# Security Policy

FraudLens AI is a local, educational demo. It is not certified for handling payment-card data or regulated financial records. Do not submit secrets, full payment-card numbers, CVV values, credentials, or unnecessary personal data.

## Reporting
Please contact the project creator using the contact details in the private repository README. Do not include live financial records or customer data in a report. Provide a minimal reproduction and affected version. Avoid public disclosure until an issue is addressed.

## Data handling
The current API reads uploads into request memory, caps CSV uploads at 8 MB and 20,000 rows, and does not intentionally persist their contents. Deployments must add HTTPS, network controls, authentication, logging controls, data-retention reviews and security testing before accepting real transaction records.
