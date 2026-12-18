Removed: no Avamar Cloud Tier guide in the corpus.
1024 chunks: 100%, half the chunks, about 10% slower ingest.

Run	Change	Hit rate
1	Baseline (chunk 512, top-k 4)	75% (15/20)
2	Corrected labels; removed 1 question not covered by the documents	89% (17/19)
3	+ product metadata filter; disambiguated 1 question	100% (19/19)
