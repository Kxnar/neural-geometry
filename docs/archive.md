# Reading the archived evidence

The [research history](history.md) links to reports from earlier checkouts. Many referenced scripts, raw inputs and checkpoints are absent from this repository. Commands in those reports describe the original environment. For the current code, start with the [README](../README.md).

The public copies at this revision remove local paths and editorial instructions. The V4 archive uses `{REPO}`, `{WORKSPACE}` and `{RESTORED_REPO}` for machine-specific roots. The directory prefix `compact-study` and source prefix `compact_study` are aliases in paths, inventories and command transcripts. The original module names and file layouts are in revision `fcaebc7`. The [warm query summary](../results/v4/warm-query-summary.txt) retains the reported figures.

Assertions about unchanged files, verification and pass status describe the original experiments. The public copies preserve measurements, decisions and failed attempts. The source and payload hashes for the omitted binaries and scripts still identify the original files. No experiment was repeated to produce these edits.

## Checksums

The table maps the original SHA-256 values to the current files. The [allocation supplement](../results/v4/allocation-supplement.json) references the report and cost audit. The [package inventory](../results/v4/integration/package-smoke/proof.json) references those files, the allocation supplement, the two reproduction transcripts, the mechanism profile, the wording audit, the warm query summary and the V3 review. Those file digests now identify the public copies. Aggregate package and execution receipts still describe the original run.

For the V3 review, the first digest uses the original Windows line endings. The public digest uses LF. For `REPRODUCE.txt`, the table gives the pre-edit repository digest. The original package had a different version with SHA-256 `c221433cbddb3d3be27113d5e8edc9fdbcd3dcfdcc784fdf1283ab7857d34509`.

| File | Original SHA-256 | Public SHA-256 |
|---|---|---|
| [results/history/successor-compact/review.md](../results/history/successor-compact/review.md) | `14c47c2b9fa3f723a058d51143c7fe65132c43b3c63e9db1cff51b160ba14bcf` | `8e777c9f12fda990e88a35d12bd142c36610cbb1f0d60a5c0f656dc524e8f3aa` |
| [results/v4/warm-query-summary.txt](../results/v4/warm-query-summary.txt) | `ba3446a1802408b820a9c45d94b074f7f889d590f6f83074b89b2e173f911d80` | `64db6370c328d5a8a4b7ce7b216d358d2f61c3fc65d109aed7c59468cf32da08` |
| [results/v4/integration/source-audits/cost.json](../results/v4/integration/source-audits/cost.json) | `1e55369073c7cd5a991bcfea8c9b95461c86e499a98e1e9b6aeee214c72118bc` | `93e4463a0125f6021466c959a482250969d78a18e00fa8510192b205f559ca8e` |
| [results/v4/integration/source-audits/wording.json](../results/v4/integration/source-audits/wording.json) | `7dc5522769153331b0c9eee2f2621f8de16af2d99a8468637f8d832683c1868e` | `b39ae1628d7607fd1babbd27c1af775053271f5879c6e1f8cd66a22909bfbd10` |
| [results/v4/report.json](../results/v4/report.json) | `f132bff47bdbab5ee9877a5b1b0c1220ea019353ffb704c1381dcf89e4f6733c` | `27a55c992372416130228a5797f49ae1b425c4ddb50feb982f5b0cc91be2e767` |
| [results/v4/mechanism-profile.json](../results/v4/mechanism-profile.json) | `ec961fb98b3203b49c4f89933c6e77c47911c5d29914d3d4c1740f89892235e0` | `300541b01764a5957efdd398232b55825e7933dd028ca887c76b75f04a427a9c` |
| [results/v4/REPRODUCE.txt](../results/v4/REPRODUCE.txt) | `8638b2ab7d423e7a99ed94ce99ca44fee388daa6d7d80733ec9beb5b35c6997a` | `cb4964bf5e5999bf1b4c62610eb018f62471b6cac06bc62cd337ecf64db58e79` |
| [results/v4/allocation-REPRODUCE.txt](../results/v4/allocation-REPRODUCE.txt) | `2291798bd160b3b7297631442a89f749f33c7caafc872411fd8d1d6edcde0bd5` | `6f960064e478b8f136103c7a60de6c3e5a9a359d1d67fb663f39003ebfbdd225` |
| [results/v4/integration/package-smoke/evidence-map.json](../results/v4/integration/package-smoke/evidence-map.json) | `4b35dad4c7c9b4619dd41be8a8bf8acce78259248acff0a58c73c037b9ab2959` | `702f2022f3006894673ac82fecf6ea3b44ea64892a36d2b8f2026d22ef7999f7` |
| [results/v4/allocation-supplement.json](../results/v4/allocation-supplement.json) | `9d5ad76f1372b6891df1d7401704832e4c07dc115f5ca2ebbb0a7901e7bdfba5` | `684c951ab050fb9a786b804e98b8d22184d94015170809f34776edaf655ac35c` |
| [results/v4/integration/package-smoke/proof.json](../results/v4/integration/package-smoke/proof.json) | `4023e92dbc66f5a769b071e3a366562a4e051ee3b89f995defd04579353c669b` | `4ceccc7b1f38cfe962d8b19157b0bb28fa48e63630d84c36b06c7934f5f3bf06` |
