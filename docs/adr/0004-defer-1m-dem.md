---
status: accepted (deferred to V4); done in V4
---

# Defer the 1 m DEM; use only the provided 100 m feature bands until V4

The challenge supplies 894 links to 1 m lidar DEM tiles, likely hundreds of GB in total. Fault scarps are the most direct surface evidence of fault traces, so terrain derivatives of this DEM (slope, curvature, hillshade and scarp-detection filters, aggregated to 100 m) are probably the largest single source of untapped signal. Ingesting it is a data-engineering project of its own, so it waits until the modelling pipeline is proven. The provided bands already include detrended elevation and its slope at 100 m. Anyone proposing improvements should raise this as a major candidate.

**Update (V4):** the tiles are Cloud-Optimized GeoTIFFs with overviews, so reading each one remotely at 4 m took about 25 minutes for all 894 instead of a 208 GB download. See [the V4 record](../iterations/v4.md).
