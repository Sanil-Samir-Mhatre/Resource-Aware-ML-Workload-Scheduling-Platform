# Gavel throughput table

Source: https://github.com/stanford-futuredata/gavel/blob/master/scheduler/physical_cluster_throughputs.json

License: MIT, included in LICENSE. Original copyright belongs to Stanford Future Data Systems.

SHA-256 of the included JSON: 4b5acfe389951edf734df26caf5bbaacbbba2df60e340758c4ed220cd65f963c

The loader uses the solo `null` value for one-GPU entries with positive rates on k80, p100 and v100. Co-location entries and unconsolidated variants are excluded. The file is kept intact for provenance. Job sizes, arrivals and memory in generated workloads are simulated assumptions.
