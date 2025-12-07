# Deep Learning Proect

## Project Plan

### Data Sources
- Wikipedia 5k
- DW 5k

### Pipeline

1. Fetch wikipedia urls
    - 5k stem
    - clean screenshot
    - responsible: Metin
2. Fetch DW urls
    - 5k
    - Adblocker
    - blacklist words:
        - Siyaset, vb.
    - responsible: Özkan
3. Postprocess images
    - truncate images by standard image ratios (16x9, 1280x720)
    - responsible: Metin
4. Generate Queries
    - responsible: Özkan, Metin