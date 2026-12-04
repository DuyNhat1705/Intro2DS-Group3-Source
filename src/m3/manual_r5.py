import pandas as pd

# Matched rows follow the order in R5_bibtex.csv.
ground_truth_manual_5 = pd.DataFrame(
    [
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'reversal',
            'ref_arxiv_id': '2309.12288'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'manning',
            'ref_arxiv_id': '1508.04025'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'bengio',
            'ref_arxiv_id': '1409.0473'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'phi',
            'ref_arxiv_id': '2306.11644'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'phi3',
            'ref_arxiv_id': '2404.14219'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'attention',
            'ref_arxiv_id': '1706.03762'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'gpt4',
            'ref_arxiv_id': '2303.08774'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'minicpm',
            'ref_arxiv_id': '2404.06395'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'mobilellm',
            'ref_arxiv_id': '2402.14905'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'noiselabels',
            'ref_arxiv_id': '2311.01108'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'noisytune',
            'ref_arxiv_id': '2202.12024'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'noisywikihow',
            'ref_arxiv_id': '2305.10709'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'noisylabel',
            'ref_arxiv_id': '2101.09763'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'schick2021s',
            'ref_arxiv_id': '2009.07118'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'sun2020mobilebert',
            'ref_arxiv_id': '2004.02984'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'qwen2.5',
            'ref_arxiv_id': '2501.15383'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'gemma3',
            'ref_arxiv_id': '2503.19786'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'llama3',
            'ref_arxiv_id': '2407.21783'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'olmo2',
            'ref_arxiv_id': '2501.00656'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'phi4',
            'ref_arxiv_id': '2503.01743'
        },
        {
            'arxiv_id': '2511.06763',
            'citation_key': 'gemini2.5',
            'ref_arxiv_id': '2507.06261'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Gibbons:2004ai',
            'ref_arxiv_id': 'hep-th/0408217'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Dutta:2006vs',
            'ref_arxiv_id': 'hep-th/0604070'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Xiao:2023two',
            'ref_arxiv_id': '2312.07127'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Papadimitriou:2005ii',
            'ref_arxiv_id': 'hep-th/0505190'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Wald:1993nt',
            'ref_arxiv_id': 'gr-qc/9307038'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Iyer:1994ys',
            'ref_arxiv_id': 'gr-qc/9403028'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Iyer:1995kg',
            'ref_arxiv_id': 'gr-qc/9503052'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Guo:2025ohn',
            'ref_arxiv_id': '2501.08214'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Chen:2025ary',
            'ref_arxiv_id': '2508.18171'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Feng:2015sbw',
            'ref_arxiv_id': '1512.09153'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Cai:2011uh',
            'ref_arxiv_id': '1104.4453'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Altschul:2009ae',
            'ref_arxiv_id': '0912.4852'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Liu:2025fxj',
            'ref_arxiv_id': '2505.07404'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Chakraborty:2017zep',
            'ref_arxiv_id': '1703.00624'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Jiang:2018sqj',
            'ref_arxiv_id': '1806.10312'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Harlow:2019yfa',
            'ref_arxiv_id': '1906.08616'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Li:2020spf',
            'ref_arxiv_id': '2008.05597'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'An:2024fzf',
            'ref_arxiv_id': '2401.15430'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Feng:2015oea',
            'ref_arxiv_id': '1509.07142'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Wu:2025jes',
            'ref_arxiv_id': '2504.00503'
        },
        {
            'arxiv_id': '2511.07209',
            'citation_key': 'Guo:2025muo',
            'ref_arxiv_id': '2504.21724'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'E',
            'ref_arxiv_id': '2002.09241'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'Bu',
            'ref_arxiv_id': '0811.1480'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'DF',
            'ref_arxiv_id': '0911.4913'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'AI',
            'ref_arxiv_id': '1009.3370'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'BY',
            'ref_arxiv_id': '1302.6045'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'AET',
            'ref_arxiv_id': '2103.09549'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'PZ',
            'ref_arxiv_id': '2007.06536'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'IJ',
            'ref_arxiv_id': '2002.09952'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'J',
            'ref_arxiv_id': 'math/0606647'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'Ga1',
            'ref_arxiv_id': '2303.05226'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'Gu1',
            'ref_arxiv_id': '2407.10562'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'MP',
            'ref_arxiv_id': '2505.16560'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'MS',
            'ref_arxiv_id': '1503.04639'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'IT',
            'ref_arxiv_id': 'math/0612219'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'IY',
            'ref_arxiv_id': 'math/0607736'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'A',
            'ref_arxiv_id': '1610.05860'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'Z',
            'ref_arxiv_id': '2411.15473'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'KN',
            'ref_arxiv_id': '1009.5904'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'MSSS',
            'ref_arxiv_id': '1002.4604'
        },
        {
            'arxiv_id': '2511.08157',
            'citation_key': 'IJY',
            'ref_arxiv_id': '1311.4891'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'baiPointDSCRobustPoint2021',
            'ref_arxiv_id': '2103.05465'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'duSharpnessAwareTrainingFree2022',
            'ref_arxiv_id': '2205.14083'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'goswamiSALSASwiftAdaptive2024',
            'ref_arxiv_id': '2407.08260'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'guanCrossLoc3DAerialGroundCrossSource2023',
            'ref_arxiv_id': '2303.17778'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'knightsGeoAdaptSelfSupervisedTestTime2024',
            'ref_arxiv_id': '2308.04638'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'komorowskiEgoNNEgocentricNeural2022',
            'ref_arxiv_id': '2110.12486'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'komorowskiImprovingPointCloud2022',
            'ref_arxiv_id': '2203.00972'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'komorowskiMinkLoc3DPointCloud2021',
            'ref_arxiv_id': '2011.04530'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'qinGeoTransformerFastRobust2023',
            'ref_arxiv_id': '2308.03768'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'sarlinSuperGlueLearningFeature2020',
            'ref_arxiv_id': '1911.11763'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'uyPointNetVLADDeepPoint2018',
            'ref_arxiv_id': '1804.03492'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'vidanapathiranaLoGG3DNetLocallyGuided2022',
            'ref_arxiv_id': '2109.08336'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'vidanapathiranaSpectralGeometricVerification2023',
            'ref_arxiv_id': '2210.04432'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'xuRINGRotoTranslationInvariant2023',
            'ref_arxiv_id': '2210.05984'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'xuTransLoc3DPointCloud2023',
            'ref_arxiv_id': '2105.11605'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'yuCoFiNetReliableCoarsetofine2021',
            'ref_arxiv_id': '2110.14076'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'cattaneoLCDNetDeepLoop2022',
            'ref_arxiv_id': '2103.05056'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'duDH3DDeepHierarchical2020',
            'ref_arxiv_id': '2007.09217'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'griffithsHOTFormerLocHierarchicalOctree2025',
            'ref_arxiv_id': '2503.08140'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'carvalhodelimaOnline6DoFGlobal2025',
            'ref_arxiv_id': '2409.16680'
        },
        {
            'arxiv_id': '2511.09170',
            'citation_key': 'hermansDefenseTripletLoss2017',
            'ref_arxiv_id': '1703.07737'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'liang2025jailbreaking',
            'ref_arxiv_id': '2501.18280'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'li2024zeroshotadversarial',
            'ref_arxiv_id': '2301.13096'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'MTEB',
            'ref_arxiv_id': '2210.07316'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'MMTEB',
            'ref_arxiv_id': '2502.13595'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'WhiteningBERT-2021',
            'ref_arxiv_id': '2104.01767'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'WhiteningSentence-2021',
            'ref_arxiv_id': '2103.15316'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'IsotropyClusters-2024',
            'ref_arxiv_id': '2402.03191'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'Ditto-2023',
            'ref_arxiv_id': '2305.10786'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'DimensionDrop-2025',
            'ref_arxiv_id': '2508.17744'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'liu2026dispersion',
            'ref_arxiv_id': '2602.00217'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'yi2025decipher',
            'ref_arxiv_id': '2510.03268'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'liang2022mind',
            'ref_arxiv_id': '2203.02053'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'anisotropyInherent2024',
            'ref_arxiv_id': '2401.12143'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'ethayarajh2019contextual',
            'ref_arxiv_id': '1909.00512'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'gao2019representation',
            'ref_arxiv_id': '1907.12009'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'mu2017allbutthetop',
            'ref_arxiv_id': '1702.01417'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'reimers2019sbert',
            'ref_arxiv_id': '1908.10084'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'gao2021simcse',
            'ref_arxiv_id': '2104.08821'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'wang2022e5',
            'ref_arxiv_id': '2212.03533'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'wren2025subspace',
            'ref_arxiv_id': '2502.08026'
        },
        {
            'arxiv_id': '2511.11041',
            'citation_key': 'nastase2025geometry',
            'ref_arxiv_id': '2509.01606'
        },
    ]
)
