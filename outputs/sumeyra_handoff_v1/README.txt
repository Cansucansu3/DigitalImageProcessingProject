Sumeyra region processing handoff v1

Preliminary results without Naz's preprocessing. Each folder contains the exact input crops and raw detector output.
binary_mask.png is a single-channel uint8 image. Background is 0 and a
detection is 255. Image A, image B, mask, scores, and overlay share coordinates.
lab_distance.npy is the original float32 symmetric LAB distance. combined.npy
is the same one-feature evidence scaled to [0,1] by dividing by 374.23254802
for the region-processing interface. The detector threshold uses raw LAB units.
diagnostics.json has raw and normalized cutoffs, counts and crop alignment warnings.
This single-threshold pipeline has one mask. The identical control is
01-bird-identical. The manifest lists dimensions and thresholds for all eight cases.
The detector output is ready for Sümeyra's region processing.
