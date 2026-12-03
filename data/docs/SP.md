---
doc_id: DOC-SP-001
title: Spur on conductor
source: Internal reviewed summary; authoritative criteria in IPC-A-600 and IPC-9121
approved: true
reviewed_by: Process Engineering (example reviewer)
review_date: 2026-01-15
defect_classes: [spur]
---
## Description
- A spur is a small copper protrusion extending from the edge of a conductor, narrowing the spacing to neighbouring features.

## Possible causes
- Incomplete etching leaves a fringe of copper beside the trace
- Dry film adhesion defects allow resist to extend beyond the intended pattern
- Artwork edge defects reproduced during imaging
- Uneven spray etching across the panel

## Recommended checks
- Measure minimum conductor spacing at the spur against the drawing tolerance
- Check nozzle clogging and spray uniformity in the etcher
- Inspect the artwork edge quality at the defect location
- Compare the defect position across panels to see if it repeats

## Corrective actions
- Clean or replace clogged etcher nozzles and verify etch uniformity with a test panel
- Replace artwork showing edge defects
- Adjust resist lamination parameters if film adhesion is suspect
- Reject boards where spacing falls below the specified minimum
