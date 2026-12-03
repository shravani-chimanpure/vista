---
doc_id: DOC-SH-001
title: Short circuit between conductors
source: Internal reviewed summary; authoritative criteria in IPC-A-600 and IPC-9121
approved: true
reviewed_by: Process Engineering (example reviewer)
review_date: 2026-01-15
defect_classes: [short]
---
## Description
- A short is unintended copper bridging two or more conductors that should be isolated.

## Possible causes
- Under-etching leaves copper between closely spaced traces
- Photoresist or phototool defects (pinholes, scratches) expose unwanted copper to the etchant
- Etchant depleted or etch conveyor speed set too high
- Conductive debris or solder-mask misregistration bridging fine-pitch conductors

## Recommended checks
- Inspect the bridging site under magnification and confirm copper is present between the conductors
- Run an electrical continuity or isolation test on the affected nets
- Review etch line speed, etchant concentration and spray pressure records for the lot
- Inspect the phototool and dry film for pinholes or contamination

## Corrective actions
- Re-etch or remove the bridge by controlled micro-cutting only if the board is reworkable per customer specification
- Recalibrate etch conveyor speed and replenish etchant to specification
- Clean or replace the phototool and improve cleanroom housekeeping at the imaging step
- Scrap boards that fail isolation testing
