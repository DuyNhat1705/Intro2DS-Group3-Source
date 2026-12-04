import pandas as pd

ground_truth_manual_1 = pd.DataFrame(
    [
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'deepseek2025r1',
            'ref_arxiv_id': '2501.12948'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'qwen2025qwen3',
            'ref_arxiv_id': '2505.09388'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'pyatkin2025ifbench',
            'ref_arxiv_id': '2507.02833'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'rein2023gpqa',
            'ref_arxiv_id': '2311.12022'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'cobbe2021gsm8k',
            'ref_arxiv_id': '2110.14168'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'lightman2023verify',
            'ref_arxiv_id': '2305.20050'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'chen2021humaneval',
            'ref_arxiv_id': '2107.03374'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'wang2024mmlupro',
            'ref_arxiv_id': '2406.01574'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'hendrycks2021mmlu',
            'ref_arxiv_id': '2009.03300'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'zellers2019hellaswag',
            'ref_arxiv_id': '1905.07830'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'shao2024deepseekmath',
            'ref_arxiv_id': '2402.03300'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'yu2025dapo',
            'ref_arxiv_id': '2503.14476'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'wei2022chain',
            'ref_arxiv_id': '2201.11903'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'wang2025adaptthink',
            'ref_arxiv_id': '2505.13417'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'fang2025thinkless',
            'ref_arxiv_id': '2505.13379'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'wang2025ton',
            'ref_arxiv_id': '2505.16854'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'tu2025autothink',
            'ref_arxiv_id': '2505.10832'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'dong2024selfplay',
            'ref_arxiv_id': '2406.13542'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'jiang2025hgpo',
            'ref_arxiv_id': '2505.14631'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'kassenaar2026learning',
            'ref_arxiv_id': '2608.20256'
        },
        {
            'arxiv_id': '2609.29109',
            'citation_key': 'zhang2026shopr1',
            'ref_arxiv_id': '2507.17842'
        },

        {
            'arxiv_id': '2609.29123',
            'citation_key': 'ho2022cfg',
            'ref_arxiv_id': '2207.12598'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'liu2022composable',
            'ref_arxiv_id': '2206.01714'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'jiang2025megatts3',
            'ref_arxiv_id': '2502.18924'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'yang2024dualspeech',
            'ref_arxiv_id': '2408.14423'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'selectivecfg2025',
            'ref_arxiv_id': '2509.19668'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'shi2026jrr',
            'ref_arxiv_id': '2606.25672'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'liu2026xvoice',
            'ref_arxiv_id': '2605.05611'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'lcg2026',
            'ref_arxiv_id': '2609.01016'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'crossaccent2026',
            'ref_arxiv_id': '2606.25403'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'lertpetchpun2026accentvector',
            'ref_arxiv_id': '2603.07534'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'zhu2026omnivoice',
            'ref_arxiv_id': '2604.00688'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'wang2025maskgct',
            'ref_arxiv_id': '2409.00750'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'chen2025f5tts',
            'ref_arxiv_id': '2410.06885'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'du2024cosyvoice2',
            'ref_arxiv_id': '2412.10117'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'zhang2023vallex',
            'ref_arxiv_id': '2303.03926'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'anastassiou2024seedtts',
            'ref_arxiv_id': '2406.02430'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'chen2022wavlm',
            'ref_arxiv_id': '2110.13900'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'radford2023whisper',
            'ref_arxiv_id': '2212.04356'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'wang2015thchs30',
            'ref_arxiv_id': '1512.01882'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'zhang2021speechocean762',
            'ref_arxiv_id': '2104.01378'
        },
        {
            'arxiv_id': '2609.29123',
            'citation_key': 'rimsky2024caa',
            'ref_arxiv_id': '2312.06681'
        },

        {
            'arxiv_id': '2609.31451',
            'citation_key': 'schick2023toolformer',
            'ref_arxiv_id': '2302.04761'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'shen2023hugginggpt',
            'ref_arxiv_id': '2303.17580'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'shinn2023reflexion',
            'ref_arxiv_id': '2303.11366'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'huang2025comfygpt',
            'ref_arxiv_id': '2503.17671'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'xu2026comfyuir1',
            'ref_arxiv_id': '2506.09790'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'xu2025filmagent',
            'ref_arxiv_id': '2501.12909'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'poesia2022synchromesh',
            'ref_arxiv_id': '2201.11227'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'wu2023visualchatgpt',
            'ref_arxiv_id': '2303.04671'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'xu2025comfyuicopilot',
            'ref_arxiv_id': '2506.05010'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'li2024animdirector',
            'ref_arxiv_id': '2408.09787'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'wu2025movieagent',
            'ref_arxiv_id': '2503.07314'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'wang2025animagents',
            'ref_arxiv_id': '2511.17906'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'huang2025filmaster',
            'ref_arxiv_id': '2506.18899'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'seedance2026',
            'ref_arxiv_id': '2604.14148'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'yao2023react',
            'ref_arxiv_id': '2210.03629'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'qin2024toolllm',
            'ref_arxiv_id': '2307.16789'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'ke2021musiq',
            'ref_arxiv_id': '2108.05997'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'kojima2022zeroshot',
            'ref_arxiv_id': '2205.11916'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'liang2025univa',
            'ref_arxiv_id': '2511.08521'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'seedream2025',
            'ref_arxiv_id': '2509.20427'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'seedance2025',
            'ref_arxiv_id': '2512.13507'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'openai2024gpt4o',
            'ref_arxiv_id': '2410.21276'
        },
        {
            'arxiv_id': '2609.31451',
            'citation_key': 'bai2025qwen3vl',
            'ref_arxiv_id': '2511.21631'
        },

        {
            'arxiv_id': '2609.32669',
            'citation_key': 'su2021rope',
            'ref_arxiv_id': '2104.09864'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'wang2024qwen2vl',
            'ref_arxiv_id': '2409.12191'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'xu2025qwen25omni',
            'ref_arxiv_id': '2503.20215'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'bolya2023tome',
            'ref_arxiv_id': '2210.09461'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'li2021fno',
            'ref_arxiv_id': '2010.08895'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'barron2021mipnerf',
            'ref_arxiv_id': '2103.13415'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'pagnoni2024blt',
            'ref_arxiv_id': '2412.09871'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'ndrope2026',
            'ref_arxiv_id': '2606.12146'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'li2024mvbench',
            'ref_arxiv_id': '2311.17005'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'hong2026worldsense',
            'ref_arxiv_id': '2502.04326'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'calvello2025continuum',
            'ref_arxiv_id': '2406.06486'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'berner2026operators',
            'ref_arxiv_id': '2506.10973'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'goel2025af3',
            'ref_arxiv_id': '2507.08128'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'bonev2025sphere',
            'ref_arxiv_id': '2505.11157'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'vuckovic2021regularity',
            'ref_arxiv_id': '2102.05628'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'castin2024smooth',
            'ref_arxiv_id': '2312.14820'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'cohen2023hilbert',
            'ref_arxiv_id': '2309.02413'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'team2024gemma2',
            'ref_arxiv_id': '2408.00118'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'chen2024fastv',
            'ref_arxiv_id': '2403.06764'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'shang2025prumerge',
            'ref_arxiv_id': '2403.15388'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'tran2024pitome',
            'ref_arxiv_id': '2405.16148'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'li2025videochatflash',
            'ref_arxiv_id': '2501.00574'
        },
        {
            'arxiv_id': '2609.32669',
            'citation_key': 'dehghani2023navit',
            'ref_arxiv_id': '2307.06304'
        },

        {
            'arxiv_id': '2609.32694',
            'citation_key': 'jin2025searchr1',
            'ref_arxiv_id': '2503.09516'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'ma2026sdsearch',
            'ref_arxiv_id': '2605.18299'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'liang2026searche1',
            'ref_arxiv_id': '2605.22511'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'meng2026craft',
            'ref_arxiv_id': '2606.29476'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'zhu2026lotapo',
            'ref_arxiv_id': '2607.13501'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'lu2026sdar',
            'ref_arxiv_id': '2605.15155'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'liang2026igsearch',
            'ref_arxiv_id': '2604.15148'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'zhong2026sight',
            'ref_arxiv_id': '2602.11551'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'wen2026smartsearch',
            'ref_arxiv_id': '2601.04888'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'wang2026skillsdskillconditionedselfdistillationmultiturn',
            'ref_arxiv_id': '2604.10674'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'wang2025igpo',
            'ref_arxiv_id': '2510.14967'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'feng2025gigpo',
            'ref_arxiv_id': '2505.10978'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'chen2025research',
            'ref_arxiv_id': '2503.19470'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'li2025searcho1',
            'ref_arxiv_id': '2501.05366'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'shao2024deepseekmath',
            'ref_arxiv_id': '2402.03300'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'qwen2025',
            'ref_arxiv_id': '2412.15115'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'wang2022e5',
            'ref_arxiv_id': '2212.03533'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'karpukhin2020dpr',
            'ref_arxiv_id': '2004.04906'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'sheng2024verl',
            'ref_arxiv_id': '2409.19256'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'yao2023react',
            'ref_arxiv_id': '2210.03629'
        },
        {
            'arxiv_id': '2609.32694',
            'citation_key': 'shi2025searchrefinethinkfacilitating',
            'ref_arxiv_id': '2505.11277'
        },
    ]
)
