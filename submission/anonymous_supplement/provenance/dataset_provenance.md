# Dataset provenance for the anonymous submission

Generated deterministically by `scripts/build_dataset_provenance.py`.

## Site 2

- Taxonomy: Dead, Healthy, Mismanaged, Smallish, Yellowish
- Training labels: 1803 files; manifest SHA-256 `19b01f8ee1ed817dbc63171831f7bebc71e2cd328d461f252de4693f0c727226`
- Validation labels: 500 files; manifest SHA-256 `a85c7e30678aad091126d1073507fad4f0ac004f421869fbd76ece025c87f908`
- Training image-name manifest: 1803 files; SHA-256 `79cc3ac3a4d722d57e31ebc65a0a770e285bb9370aade7ae844a1b3293c2ce3d`
- Validation image-name manifest: 500 files; SHA-256 `d55d239ce33e4d19dc95f4402ac47f3aa4c7ec50fbee37a58fce7b31f743800c`
- Training box counts: {"Dead": 234, "Healthy": 89958, "Mismanaged": 431, "Smallish": 26644, "Yellowish": 1473}
- Validation box counts: {"Dead": 61, "Healthy": 24884, "Mismanaged": 95, "Smallish": 7395, "Yellowish": 411}

The Site 2 image counts/split match the 1,803/500 setup discussed by Thapa et al., but this study retains the original five-class Zheng taxonomy. It is therefore not claimed as a direct reproduction of Thapa et al.'s corrected four-class annotation experiment.

### Spatial-overlap audit

There are no exact SHA-256 duplicate files across the realised Site 2 train and validation directories. Nevertheless, the final two filename tokens encode the origin of each 1024 x 1024 crop within the source dimensions encoded by the first two tokens. A coordinate audit found that all 500 validation crops overlap at least one training crop. The maximum-overlap fraction per validation image ranges from 74.49% to 99.41% (median 91.22%). Aligned-pixel comparison of the 20 strongest pairs produced median correlation 0.9982, confirming that the coordinate intersections contain the same source imagery. The full audit and its per-image results are in `diagnostics/`.

The fixed Site 2 partition is therefore documented as a within-source optimization partition, not an independent spatial-generalization test.

## Site 1

- Source annotation: `data/coco/annotations/instances_train2017.json`
- Direct SHA-256: `13cf01749f453aba0e139b424628af659627e73295a750e09968d440f24cbfbc`
- Images: 828; annotations: 86994
- Source categories: [{"id": 1, "name": "Dead", "instances": 266}, {"id": 2, "name": "Healthy", "instances": 72219}, {"id": 3, "name": "Grass", "instances": 319}, {"id": 4, "name": "Small", "instances": 11185}, {"id": 5, "name": "Yellow", "instances": 3005}]
- Model mapping: {"1": "Dead", "2": "Healthy", "3": "Mismanaged (source name: Grass)", "4": "Smallish (source name: Small)", "5": "Yellowish (source name: Yellow)"}

Category 3 is named `Grass` in the source JSON and contains 319 instances. It is mapped to `Mismanaged` because this count matches the 319 Mismanaged training instances reported for Site 1 by Zheng et al. This is documented as taxonomy alignment rather than independent visual relabelling.

## Hash construction

Directory manifest hashes are SHA-256 digests of UTF-8 lines '<filename>\t<file_sha256>\n' sorted case-insensitively by filename.
