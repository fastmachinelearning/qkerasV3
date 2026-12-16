# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/fastmachinelearning/qkerasV3/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                       |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|----------------------------------------------------------- | -------: | -------: | -------: | -------: | ------: | --------: |
| qkeras/\_\_init\_\_.py                                     |       22 |        0 |        0 |        0 |    100% |           |
| qkeras/b2t.py                                              |       28 |       12 |       16 |        2 |     50% |93, 105-116 |
| qkeras/base\_quantizer.py                                  |       32 |        5 |       10 |        3 |     81% |33, 52-\>59, 73, 83, 88, 93 |
| qkeras/bn\_folding\_utils.py                               |       78 |        6 |       40 |        7 |     87% |47, 53-\>52, 67, 105-\>108, 140, 211, 225-226 |
| qkeras/callbacks.py                                        |      110 |       25 |       42 |        9 |     76% |31-35, 39-44, 47-53, 56-59, 63, 67-70, 115, 120, 149, 167-\>169, 169-\>171, 171-\>180, 199-\>198, 222-\>exit, 233-234 |
| qkeras/codebook.py                                         |      106 |       76 |       20 |        1 |     26% |40-43, 78-126, 155-\>158, 186-218 |
| qkeras/estimate.py                                         |      302 |      107 |      146 |       32 |     60% |79-138, 147-224, 268, 269-\>272, 271, 273, 313, 320-323, 327, 342, 364-365, 370, 389, 399-411, 443-\>446, 451, 453, 468-\>471, 476, 478, 494-\>497, 502, 504, 522-\>525, 532, 534, 536, 539-572, 574-\>607, 594-\>597, 602, 604, 643-\>642 |
| qkeras/ops\_portable.py                                    |       52 |       29 |       16 |        3 |     38% |27-28, 32-33, 37-38, 55-60, 65-75, 81-90, 94, 96 |
| qkeras/pruning.py                                          |      297 |       23 |      100 |        9 |     91% |98, 111, 138, 149-150, 175, 197, 199, 243, 253, 370, 380, 383, 521-528, 535, 582, 608-\>610 |
| qkeras/qconv2d\_batchnorm.py                               |      129 |        5 |       32 |        8 |     92% |155, 170, 232-\>235, 256-\>259, 276-\>279, 288, 337, 357, 391-\>395 |
| qkeras/qconvolutional.py                                   |      453 |       70 |      176 |       37 |     79% |55, 67, 68-\>79, 71-78, 128, 131, 152-\>156, 198-\>208, 210, 224, 235, 287, 290, 322, 363, 390, 408, 431, 442, 502-\>507, 508, 552-\>562, 564, 576, 579, 639-\>644, 645, 691-\>701, 703, 719, 722, 808-\>813, 845, 860, 888-\>898, 902, 924, 1010-\>1015, 1075-\>1085, 1087, 1109, 1159, 1162, 1218, 1224, 1228, 1284, 1294, 1323, 1334, 1395-1486 |
| qkeras/qdense\_batchnorm.py                                |      120 |       31 |       28 |        7 |     72% |210-\>213, 234-\>237, 254-\>257, 266, 272, 283, 309, 312-326, 329, 336, 346-367, 370-372, 375-377 |
| qkeras/qdepthwise\_conv2d\_transpose.py                    |      104 |       30 |       24 |        4 |     69% |97, 123-153, 192, 199-229, 257, 289-290, 353-357 |
| qkeras/qdepthwiseconv2d\_batchnorm.py                      |      131 |       10 |       32 |        9 |     88% |156, 164, 179, 246-\>249, 255, 260-\>264, 276-\>279, 326, 346, 383-\>386, 398-400, 403-405 |
| qkeras/qlayers.py                                          |      303 |       36 |       84 |       17 |     85% |100-101, 183-184, 190, 196, 279-280, 301, 313-314, 318, 326, 330-\>335, 368-\>377, 438, 442, 498, 501-514, 517-518, 524, 552, 558-560, 571, 625, 628, 690-\>692, 723, 734, 751, 770, 778-781 |
| qkeras/qmac.py                                             |       49 |        4 |        8 |        4 |     86% |78-\>80, 80-\>83, 109, 121-\>130, 162, 169, 172 |
| qkeras/qnormalization.py                                   |      129 |       75 |       46 |        4 |     41% |120-123, 126-129, 132-136, 139-143, 163-303, 346 |
| qkeras/qoctave.py                                          |      188 |      180 |      126 |        0 |      3% |30-46, 68-379, 401-654 |
| qkeras/qpooling.py                                         |       77 |        7 |       20 |        5 |     88% |86, 106, 125, 158, 186, 200, 219 |
| qkeras/qrecurrent.py                                       |      359 |       46 |       78 |       20 |     82% |46, 48, 55, 57, 108-\>104, 119-\>124, 171-\>177, 178-\>180, 229, 314-\>319, 364-369, 375-\>379, 395-\>400, 412-\>419, 431-437, 490, 577-\>582, 635, 639, 650-\>655, 665-666, 674-677, 683-708, 795 |
| qkeras/qseparable\_conv2d\_transpose.py                    |      113 |       20 |       28 |        3 |     79% |107, 136, 209, 218-252, 406-410 |
| qkeras/qtools/DnC/divide\_and\_conquer.py                  |      253 |       57 |       62 |       12 |     74% |86, 90, 105-106, 117-118, 158, 181-\>184, 257, 348, 363, 435-462, 474-514, 540-\>exit, 562-571, 599-615, 636, 728-738, 771-790, 926 |
| qkeras/qtools/DnC/dnc\_layer\_cost\_ace.py                 |       76 |       57 |        8 |        1 |     24% |125-231, 248 |
| qkeras/qtools/\_\_init\_\_.py                              |        2 |        0 |        0 |        0 |    100% |           |
| qkeras/qtools/config\_public.py                            |        1 |        0 |        0 |        0 |    100% |           |
| qkeras/qtools/generate\_layer\_data\_type\_map.py          |      342 |       97 |      180 |       31 |     69% |90-119, 176-\>178, 178-\>181, 182, 184, 275, 280, 306-310, 338-339, 362, 464, 469-490, 531, 536, 568, 609-689, 717-\>749, 732, 737, 754, 757, 807-812, 822-\>830, 871-882, 944-955, 965, 970, 989-996, 1002-\>1006, 1017-\>1022, 1023-1034, 1059-1076 |
| qkeras/qtools/interface.py                                 |      103 |       14 |       54 |        5 |     85% |27-54, 64-\>110, 69, 95-\>100, 126-\>129, 173-\>exit |
| qkeras/qtools/qenergy/\_\_init\_\_.py                      |        1 |        0 |        0 |        0 |    100% |           |
| qkeras/qtools/qenergy/qenergy.py                           |      164 |       38 |       76 |       15 |     72% |90, 98, 102-105, 112, 130, 145-151, 154-\>163, 174-184, 210-\>223, 232, 245-254, 256-\>265, 342-358, 385-389, 416 |
| qkeras/qtools/qgraph.py                                    |      195 |       52 |       96 |        7 |     72% |77-\>72, 81-112, 295-305, 311-321, 347-348, 354, 374-377, 385, 396-413, 442-446 |
| qkeras/qtools/qtools\_util.py                              |      171 |       36 |       64 |       12 |     75% |44, 68-81, 98-99, 107, 113, 127, 155-156, 190-199, 263-265, 274, 308-312, 339, 362-365, 436 |
| qkeras/qtools/quantized\_operators/\_\_init\_\_.py         |       11 |        0 |        0 |        0 |    100% |           |
| qkeras/qtools/quantized\_operators/accumulator\_factory.py |       11 |        1 |        4 |        1 |     87% |        46 |
| qkeras/qtools/quantized\_operators/accumulator\_impl.py    |       61 |       10 |        2 |        1 |     83% |47, 66, 81, 120-130, 134 |
| qkeras/qtools/quantized\_operators/adder\_factory.py       |       15 |        0 |        0 |        0 |    100% |           |
| qkeras/qtools/quantized\_operators/adder\_impl.py          |       56 |       10 |        2 |        1 |     81% |42, 75-76, 80, 88-89, 109-111, 115 |
| qkeras/qtools/quantized\_operators/divider\_factory.py     |       20 |        2 |        2 |        1 |     86% |   162-166 |
| qkeras/qtools/quantized\_operators/divider\_impl.py        |       72 |       53 |       16 |        0 |     22% |28-30, 35, 42-54, 59, 67-105, 109, 119-148, 152 |
| qkeras/qtools/quantized\_operators/fused\_bn\_factory.py   |       23 |        1 |        4 |        1 |     93% |       121 |
| qkeras/qtools/quantized\_operators/merge\_factory.py       |      124 |       15 |       40 |        9 |     84% |41, 43, 46-47, 79-80, 83, 94, 169-170, 173, 184, 216-219 |
| qkeras/qtools/quantized\_operators/multiplier\_factory.py  |       16 |        0 |        0 |        0 |    100% |           |
| qkeras/qtools/quantized\_operators/multiplier\_impl.py     |      166 |       50 |       40 |        9 |     64% |47, 50, 53, 88, 95, 101, 105-115, 131-141, 145, 218, 227-228, 252-\>278, 264, 268-276, 295-317, 321 |
| qkeras/qtools/quantized\_operators/qbn\_factory.py         |       47 |       27 |       14 |        2 |     36% |66-74, 83-121 |
| qkeras/qtools/quantized\_operators/quantizer\_factory.py   |       55 |        6 |       22 |        2 |     90% |110, 116-118, 129-130 |
| qkeras/qtools/quantized\_operators/quantizer\_impl.py      |      237 |       41 |       42 |        8 |     77% |33-37, 55-\>63, 57, 276, 284, 383, 386, 402, 413-416, 445, 463-494, 510-525, 530-531 |
| qkeras/qtools/quantized\_operators/subtractor\_factory.py  |        9 |        6 |        4 |        0 |     23% |     51-58 |
| qkeras/qtools/run\_qtools.py                               |      105 |       67 |       28 |        3 |     34% |45-\>48, 49, 78-79, 84-85, 109-111, 132-145, 150-177, 185-217, 222-255, 265 |
| qkeras/qtools/settings.py                                  |       75 |       22 |        4 |        0 |     72% |61-62, 66-67, 71-72, 76-77, 81-82, 86-87, 91-92, 96-97, 101-102, 106-107, 115-116 |
| qkeras/quantizer\_imports.py                               |        0 |        0 |        0 |        0 |    100% |           |
| qkeras/quantizer\_registry.py                              |        7 |        0 |        0 |        0 |    100% |           |
| qkeras/quantizers.py                                       |     1353 |      314 |      460 |       80 |     72% |55, 152, 216, 256-\>263, 327, 334-340, 370-\>373, 523, 557, 573, 579-\>exit, 588, 593, 598, 603-612, 671, 687-689, 695, 910, 917-918, 923-927, 949, 957, 987, 995-996, 1018, 1060-1070, 1076-1090, 1096-1137, 1142-\>exit, 1147-1148, 1152-1153, 1159-1168, 1172-1186, 1189-1191, 1195, 1198-1207, 1319, 1351, 1358, 1450-1453, 1482, 1508, 1516, 1542, 1646-1656, 1660, 1663-1673, 1680, 1703-1704, 1708-1711, 1715, 1719, 1722-1723, 1769-\>1771, 1773, 1775, 1779, 1795, 1808, 1812, 1877, 1941-1955, 1964, 1968-1969, 1976-1978, 2007-2008, 2040-2041, 2046, 2053, 2059, 2062-2069, 2154, 2161-\>2163, 2165-2170, 2172-2175, 2177, 2179, 2181, 2192, 2197-2213, 2222, 2267, 2269, 2316-2326, 2337-2339, 2342, 2347, 2375-2376, 2381, 2388, 2394, 2397-2402, 2503, 2505, 2507, 2592, 2598-2609, 2613-2627, 2686-2691, 2711-2716, 2720-2725, 2729, 2732-2738, 2778, 2780, 2782, 2848-2855, 2879, 2882-2888, 2961, 2999, 3097-3106, 3136, 3253-\>3255, 3256, 3258, 3260, 3266-\>3269, 3316, 3332-3338, 3342, 3361-3372, 3452-3482, 3507-3519, 3524-3532, 3567-\>3569, 3577, 3583-3603 |
| qkeras/range\_analysis.py                                  |      476 |       62 |      212 |       37 |     84% |107, 112-113, 123, 147, 150-152, 154, 156, 203, 220, 223, 226, 234, 268, 307, 319-321, 324-346, 349, 379, 390, 413-415, 418, 420, 432-\>434, 438-441, 448, 514-\>489, 520-\>523, 542-543, 580, 590-591, 600, 616-\>618, 619-\>618, 628, 631-\>626, 646-\>648, 702-703, 731, 739-742, 812, 871, 907, 908-\>915, 967-968, 980-\>exit |
| qkeras/registry.py                                         |        9 |        0 |        2 |        0 |    100% |           |
| qkeras/safe\_eval.py                                       |       86 |       14 |       30 |        4 |     81% |32-36, 72-74, 82-86, 97, 99, 129 |
| qkeras/utils.py                                            |      703 |      190 |      336 |       45 |     69% |158-\>164, 189-\>194, 267-268, 307, 309, 311, 312-\>315, 317-\>319, 377, 394, 430, 443, 446-449, 455-458, 490-501, 574-575, 690-\>694, 700-743, 795, 814, 864, 877, 892, 897, 900-915, 948-\>950, 961, 965-1013, 1025-1043, 1054, 1068, 1082-1084, 1131-\>1134, 1140-1142, 1159-\>1163, 1202-\>1206, 1219-1242, 1266-\>1294, 1342-1445, 1458-1483, 1522-\>1524, 1528-\>1530, 1534-\>1538, 1542-\>1544, 1588, 1592, 1600, 1602, 1604, 1652, 1658-\>1664, 1669 |
| **TOTAL**                                                  | **8227** | **2039** | **2876** |  **471** | **71%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/fastmachinelearning/qkerasV3/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/fastmachinelearning/qkerasV3/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/fastmachinelearning/qkerasV3/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/fastmachinelearning/qkerasV3/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Ffastmachinelearning%2FqkerasV3%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/fastmachinelearning/qkerasV3/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.