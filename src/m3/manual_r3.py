import pandas as pd

# Matched rows follow the order in R3_bibtex.csv.
ground_truth_manual_3 = pd.DataFrame(
    [
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'whowhen',
            'ref_arxiv_id': '2505.00212'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'wang2026trajaudit',
            'ref_arxiv_id': '2605.26563'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'mast',
            'ref_arxiv_id': '2503.13657'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'trail',
            'ref_arxiv_id': '2505.08638'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'agentrx',
            'ref_arxiv_id': '2602.02475'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'mpbench',
            'ref_arxiv_id': '2603.25001'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'traceelephant',
            'ref_arxiv_id': '2604.22708'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'whowhenpro',
            'ref_arxiv_id': '2607.09996'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'failureprocess',
            'ref_arxiv_id': '2607.09510'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'horizon',
            'ref_arxiv_id': '2604.11978'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'swebenchpro',
            'ref_arxiv_id': '2509.16941'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'terminalbench2',
            'ref_arxiv_id': '2601.11868'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'travelplanner',
            'ref_arxiv_id': '2402.01622'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'vitabench',
            'ref_arxiv_id': '2509.26490'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'echo',
            'ref_arxiv_id': '2510.04886'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'famas',
            'ref_arxiv_id': '2509.13782'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'cdc',
            'ref_arxiv_id': '2509.08682'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'correct',
            'ref_arxiv_id': '2509.24088'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'chief',
            'ref_arxiv_id': '2602.23701'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'falat',
            'ref_arxiv_id': '2606.00765'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'raffles',
            'ref_arxiv_id': '2509.06822'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'safari',
            'ref_arxiv_id': '2606.24626'
        },
        {
            'arxiv_id': '2608.15242',
            'citation_key': 'klie2024annotationquality',
            'ref_arxiv_id': '2307.08153'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'ye2024openfedllm',
            'ref_arxiv_id': '2402.06954'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'shazeer2017outrageously',
            'ref_arxiv_id': '1701.06538'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'mei2024fedmoe',
            'ref_arxiv_id': '2408.11304'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'zhan2024fedmoe',
            'ref_arxiv_id': '2411.02115'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'ghosh2020efficient',
            'ref_arxiv_id': '2006.04088'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'hu2022lora',
            'ref_arxiv_id': '2106.09685'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'liu2025flex',
            'ref_arxiv_id': '2506.00965'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'Yi2024pFedMoEDP',
            'ref_arxiv_id': '2402.01350'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'wang2026myth',
            'ref_arxiv_id': '2604.09780'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'fedus2022switch',
            'ref_arxiv_id': '2101.03961'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'mcmahan2017communication',
            'ref_arxiv_id': '1602.05629'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'kairouz2021advances',
            'ref_arxiv_id': '1912.04977'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'li2020federated',
            'ref_arxiv_id': '1812.06127'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'tan2022towards',
            'ref_arxiv_id': '2103.00710'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'Sattler2019ClusteredFL',
            'ref_arxiv_id': '1910.01991'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'avinash2026task',
            'ref_arxiv_id': '2603.11114'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'zhou2025fedsem',
            'ref_arxiv_id': '2503.06058'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'duan2021fedgroup',
            'ref_arxiv_id': '2010.06870'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'zeng2025stocfl',
            'ref_arxiv_id': '2303.00897'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'guo2020pfl',
            'ref_arxiv_id': '2012.15589'
        },
        {
            'arxiv_id': '2608.15311',
            'citation_key': 'alpaca23',
            'ref_arxiv_id': '2311.09672'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'langosco+2022',
            'ref_arxiv_id': '2105.14111'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'shah+2022',
            'ref_arxiv_id': '2210.01790'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'turpin+2023',
            'ref_arxiv_id': '2305.04388'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'lanham+2023',
            'ref_arxiv_id': '2307.13702'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'pezeshkpour+2023',
            'ref_arxiv_id': '2308.11483'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'zheng+2023',
            'ref_arxiv_id': '2309.03882'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'hubinger+2024',
            'ref_arxiv_id': '2401.05566'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'denison+2024',
            'ref_arxiv_id': '2406.10162'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'macdiarmid+2025',
            'ref_arxiv_id': '2511.18397'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'whyKnowDontSay+2026',
            'ref_arxiv_id': '2603.26410'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'cobbe+2021',
            'ref_arxiv_id': '2110.14168'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'qwen+2024',
            'ref_arxiv_id': '2412.15115'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'dubey+2024',
            'ref_arxiv_id': '2407.21783'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'gemma+2025',
            'ref_arxiv_id': '2503.19786'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'shao+2024deepseekmath',
            'ref_arxiv_id': '2402.03300'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'hu+2021',
            'ref_arxiv_id': '2106.09685'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'hendrycks+2020',
            'ref_arxiv_id': '2009.03300'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'zhengJudge+2023',
            'ref_arxiv_id': '2306.05685'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'amodei+2016',
            'ref_arxiv_id': '1606.06565'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'skalse+2022',
            'ref_arxiv_id': '2209.13085'
        },
        {
            'arxiv_id': '2608.15445',
            'citation_key': 'carlini+2024',
            'ref_arxiv_id': '2302.10149'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'alaifari2019stable',
            'ref_arxiv_id': '1609.00034'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'arias2025scattering',
            'ref_arxiv_id': '2505.20950'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'bronstein2017geometric',
            'ref_arxiv_id': '1611.08097'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'BrunaMallat2013',
            'ref_arxiv_id': '1203.1513'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'cahill2025group',
            'ref_arxiv_id': '2205.14039'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'ChengMorelAllysMenardMallat2024',
            'ref_arxiv_id': '2306.17210'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'ChewEtAl2024',
            'ref_arxiv_id': '2208.08561'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'CzajaLi2019',
            'ref_arxiv_id': '1606.08677'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'CzajaKolstoeKoralov2024',
            'ref_arxiv_id': '2410.21030'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'EickenbergExarchakisHirnMallatThiry2018',
            'ref_arxiv_id': '1805.00571'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'FuhrGetter2025',
            'ref_arxiv_id': '2406.05121'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'fuhr2025cheeger',
            'ref_arxiv_id': '2512.24169'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'getter2025digital',
            'ref_arxiv_id': '2502.15004'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'getter2026stability',
            'ref_arxiv_id': '2607.21578'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'Mallat2012',
            'ref_arxiv_id': '1101.2286'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'mallat2015phase',
            'ref_arxiv_id': '1404.1183'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'NicolaTrapasso2023',
            'ref_arxiv_id': '2205.11142'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'SprechmannBrunaLeCun2015',
            'ref_arxiv_id': '1412.7022'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'Waldspurger2017',
            'ref_arxiv_id': '1605.07464'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'WiatowskiBolcskei2018',
            'ref_arxiv_id': '1512.06293'
        },
        {
            'arxiv_id': '2608.18064',
            'citation_key': 'wiatowski2017energy',
            'ref_arxiv_id': '1704.03636'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'agarwal2024policy',
            'ref_arxiv_id': '2306.13649'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'peruzzo2026knowledge',
            'ref_arxiv_id': '2606.06078'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'sun2024autoregressive',
            'ref_arxiv_id': '2406.06525'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'tian2024visual',
            'ref_arxiv_id': '2404.02905'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'teng2025accelerating',
            'ref_arxiv_id': '2410.01699'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'hinton2015distilling',
            'ref_arxiv_id': '1503.02531'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'kim2016sequence',
            'ref_arxiv_id': '1606.07947'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'leviathan2023fast',
            'ref_arxiv_id': '2211.17192'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'chen2023speculative',
            'ref_arxiv_id': '2302.01318'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'he2024zipar',
            'ref_arxiv_id': '2412.04062'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'wang2026continuous',
            'ref_arxiv_id': '2411.11925'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'jang2025lantern',
            'ref_arxiv_id': '2410.03355'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'park2025lanternpp',
            'ref_arxiv_id': '2502.06352'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'teng2025sjdpp',
            'ref_arxiv_id': '2512.07503'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'so2025gsd',
            'ref_arxiv_id': '2508.07747'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'so2026scd',
            'ref_arxiv_id': '2510.24211'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'teng2025sjd2',
            'ref_arxiv_id': '2510.08994'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'shan2026sjdvp',
            'ref_arxiv_id': '2603.27115'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'yu2026sjdpv',
            'ref_arxiv_id': '2603.06666'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'kang2026sjdpac',
            'ref_arxiv_id': '2603.18599'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'liao2026pjd',
            'ref_arxiv_id': '2606.05703'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'lei2026pathrelax',
            'ref_arxiv_id': '2606.10492'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'zhang2025batchspec',
            'ref_arxiv_id': '2510.22876'
        },
        {
            'arxiv_id': '2608.18183',
            'citation_key': 'iso2026accelerating',
            'ref_arxiv_id': '2604.26779'
        },
    ]
)
