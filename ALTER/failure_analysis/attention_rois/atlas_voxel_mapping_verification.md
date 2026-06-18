# Atlas Voxel Mapping Verification

Atlas file: `/home/user/ankit/Brain_graph1/atlas_cache/ADHD200_parcellations/ADHD200_parcellate_200.nii.gz`

Shape: `(49, 58, 47)`

Voxel size: `(np.float32(4.0), np.float32(4.0), np.float32(4.0))`

Affine:

```text
[[  -4.   -0.   -0.   96.]
 [  -0.    4.   -0. -132.]
 [   0.    0.    4.  -70.]
 [   0.    0.    0.    1.]]
```

Nonzero atlas voxels: `33697`

Atlas labels present: `190` labels, range `1-200`

Missing labels from 1..200: `10` -> `[2, 5, 11, 25, 34, 68, 82, 95, 126, 191]`


## ROI mapping table checks

Rows in anatomy CSV: `200`

Unique assigned atlas labels: `200`

Duplicate assigned atlas labels: `0`

Rows with zero atlas voxels: `10`

Rows with no Harvard-Oxford anatomical overlap: `20`

Rows with no Yeo 7-network overlap: `33`

Rows with best anatomical overlap fraction < 0.10: `27`


## Empty atlas-label rows

```csv
rank,roi_index,craddock_label_assumed,attention_strength
12,190,191,3.69638062
16,67,68,3.68207002
59,81,82,3.42234087
62,4,5,3.41333508
81,33,34,3.31613278
95,94,95,3.25328875
104,1,2,3.2076385
123,10,11,3.08620882
130,24,25,3.02852821
180,125,126,2.56963062
```

## Interpretation

The atlas is geometrically usable as a 4 mm MNI-like spatial reference and now uses a global +1 ROI-to-label offset with no duplicate label assignments. However, this ADHD200 200-parcel atlas contains only 190 nonzero parcel labels out of labels 1..200, so 10 ROI indices have no voxel parcel in this reference. Therefore the mapping is acceptable for approximate LLM metadata, but it is not an exact voxel mapping for all 200 model ROIs. Use cautious language such as "approximate atlas-overlap annotation".