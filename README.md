# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/fastmachinelearning/qkerasV3/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                       |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|----------------------------------------------------------- | -------: | -------: | -------: | -------: | ------: | --------: |
| qkeras/\_\_init\_\_.py                                     |       24 |        0 |        0 |        0 |    100% |           |
| qkeras/\_backend.py                                        |       46 |        2 |       12 |        0 |     97% |     68-69 |
| qkeras/b2t.py                                              |       28 |       12 |       16 |        2 |     50% |93, 105-116 |
| qkeras/base\_quantizer.py                                  |       32 |        5 |       10 |        3 |     81% |33, 52-\>59, 73, 83, 88, 93 |
| qkeras/bn\_folding\_utils.py                               |       78 |        6 |       40 |        7 |     87% |47, 53-\>52, 67, 105-\>108, 140, 211, 225-226 |
| qkeras/callbacks.py                                        |      110 |       25 |       42 |        9 |     76% |31-35, 39-44, 47-53, 56-59, 63, 67-70, 115, 120, 149, 167-\>169, 169-\>171, 171-\>180, 199-\>198, 222-\>exit, 233-234 |
| qkeras/codebook.py                                         |      106 |        3 |       20 |        3 |     95% |105-106, 155-\>158, 206 |
| qkeras/estimate.py                                         |      303 |       70 |      146 |       37 |     72% |96, 128-134, 137, 149, 170-196, 269, 270-\>273, 272, 274, 314, 321-324, 328, 343, 365-366, 371, 390, 400-412, 444-\>447, 452, 454, 469-\>472, 477, 479, 495-\>498, 503, 505, 523-\>526, 533, 535, 537, 540-573, 575-\>608, 595-\>598, 603, 605, 644-\>643 |
| qkeras/ops\_portable.py                                    |       52 |       27 |       16 |        4 |     43% |27-28, 32-33, 37-38, 55-60, 65-75, 84-90, 94, 96 |
| qkeras/pruning.py                                          |      297 |       23 |      100 |        9 |     91% |98, 111, 138, 149-150, 175, 197, 199, 243, 253, 370, 380, 383, 521-528, 535, 582, 608-\>610 |
| qkeras/qconv2d\_batchnorm.py                               |      130 |        5 |       32 |        8 |     92% |155, 170, 232-\>237, 260-\>263, 280-\>283, 292, 341, 361, 395-\>399 |
| qkeras/qconvolutional.py                                   |      453 |       46 |      176 |       42 |     85% |55, 67, 68-\>79, 71-78, 128, 131, 152-\>156, 198-\>208, 210, 224, 235, 322, 363, 390, 408, 431, 442, 502-\>507, 508, 552-\>562, 564, 576, 579, 639-\>644, 645, 691-\>701, 703, 719, 722, 808-\>813, 845, 860, 888-\>898, 902, 924, 1010-\>1015, 1075-\>1085, 1087, 1109, 1159, 1162, 1218, 1224, 1228, 1284, 1294, 1323, 1334, 1421-\>1427, 1423, 1427-\>1432, 1448-\>1454, 1450, 1455, 1479-\>1484 |
| qkeras/qdense\_batchnorm.py                                |      127 |        5 |       28 |        7 |     92% |219-\>224, 247-\>250, 267-\>270, 279, 322, 342, 349, 363, 373-\>377 |
| qkeras/qdepthwise\_conv2d\_transpose.py                    |      104 |       30 |       24 |        4 |     69% |97, 123-153, 192, 199-229, 257, 289-290, 353-357 |
| qkeras/qdepthwiseconv2d\_batchnorm.py                      |      130 |        6 |       34 |        9 |     91% |156, 164, 179, 246-\>251, 259, 264-\>268, 280-\>283, 330, 350, 387-\>390 |
| qkeras/qlayers.py                                          |      303 |       34 |       84 |       17 |     86% |100-101, 183-184, 190, 279-280, 301, 313-314, 318, 326, 330-\>335, 368-\>377, 438, 442, 498, 501-514, 517-518, 524, 552, 558-560, 571, 625, 628, 690-\>692, 723, 751, 770, 778-781 |
| qkeras/qmac.py                                             |       49 |        4 |        8 |        4 |     86% |78-\>80, 80-\>83, 109, 121-\>130, 162, 169, 172 |
| qkeras/qnormalization.py                                   |      130 |       17 |       46 |        5 |     88% |120-123, 126-129, 132-136, 139-143, 259, 264-266, 270-272, 293, 349 |
| qkeras/qoctave.py                                          |      188 |       32 |      126 |       27 |     77% |91-135, 145-\>191, 146-\>191, 187, 192-\>244, 240, 244-\>307, 248-251, 298, 302-\>307, 349, 357-360, 365, 409-444, 454-\>493, 455-\>493, 488-\>493, 494-\>536, 531-\>536, 536-\>592, 540-543, 582-\>587, 587-\>592, 626-\>631, 635-638, 643, 649-\>652 |
| qkeras/qpooling.py                                         |       77 |        6 |       20 |        4 |     90% |86, 125, 158, 186, 200, 219 |
| qkeras/qrecurrent.py                                       |      359 |        8 |       78 |       19 |     94% |46, 48, 55, 57, 108-\>104, 119-\>124, 171-\>177, 178-\>180, 229, 314-\>319, 375-\>379, 395-\>400, 412-\>419, 434-\>436, 490, 577-\>582, 643, 654-\>659, 679-\>681, 691-\>693, 697-\>705, 804 |
| qkeras/qseparable\_conv2d\_transpose.py                    |      113 |       20 |       28 |        3 |     79% |107, 136, 209, 218-252, 406-410 |
| qkeras/qtools/DnC/divide\_and\_conquer.py                  |      253 |       57 |       62 |       12 |     74% |86, 90, 105-106, 117-118, 158, 181-\>184, 257, 348, 363, 435-462, 474-514, 540-\>exit, 562-571, 599-615, 636, 728-738, 771-790, 926 |
| qkeras/qtools/DnC/dnc\_layer\_cost\_ace.py                 |       77 |       57 |        8 |        1 |     25% |126-232, 249 |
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
| qkeras/quantizers.py                                       |     1353 |      221 |      460 |       98 |     79% |152, 216, 256-\>263, 327, 334-340, 370-\>373, 523, 557, 573, 579-\>exit, 588, 593, 598, 603-612, 671, 687-689, 695, 910, 918, 923-927, 957, 987, 995-996, 1062-\>1067, 1087-1088, 1142-\>exit, 1147-1148, 1152-1153, 1159-1168, 1175, 1179-1181, 1183, 1189-1191, 1195, 1198-1207, 1319, 1358, 1450-1453, 1482, 1508, 1516, 1542, 1650, 1653, 1655, 1660, 1663-1673, 1680, 1703-1704, 1708-1711, 1715, 1719, 1722-1723, 1769-\>1771, 1773, 1775, 1779, 1795, 1808, 1812, 1877, 1944-\>1946, 1952, 1954, 1964, 1968-1969, 1976-1978, 2007-2008, 2040-2041, 2046, 2053, 2059, 2062-2069, 2154, 2161-\>2163, 2165-2170, 2172-2175, 2177, 2179, 2181, 2192, 2197-2213, 2222, 2267, 2269, 2319-\>2321, 2323, 2325, 2337-2339, 2342, 2347, 2375-2376, 2381, 2388, 2394, 2397-2402, 2505, 2507, 2592, 2598-2609, 2613-2627, 2687-\>2689, 2690, 2711-2716, 2720-2725, 2729, 2732-2738, 2778, 2780, 2782, 2850, 2852, 2854, 2879, 2882-2888, 2961, 2999, 3101, 3103, 3136, 3256, 3258, 3260, 3319, 3335-3341, 3474, 3476-3479, 3481, 3509-3521, 3526-3534, 3569-\>3571, 3579, 3585-3605 |
| qkeras/range\_analysis.py                                  |      476 |       62 |      212 |       37 |     84% |107, 112-113, 123, 147, 150-152, 154, 156, 203, 220, 223, 226, 234, 268, 307, 319-321, 324-346, 349, 379, 390, 413-415, 418, 420, 432-\>434, 438-441, 448, 514-\>489, 520-\>523, 542-543, 580, 590-591, 600, 616-\>618, 619-\>618, 628, 631-\>626, 646-\>648, 702-703, 731, 739-742, 812, 871, 907, 908-\>915, 967-968, 980-\>exit |
| qkeras/registry.py                                         |        9 |        0 |        2 |        0 |    100% |           |
| qkeras/safe\_eval.py                                       |       86 |       14 |       30 |        4 |     81% |32-36, 72-74, 82-86, 97, 99, 129 |
| qkeras/utils.py                                            |      705 |      130 |      338 |       54 |     78% |158-\>164, 189-\>194, 267-268, 307, 309, 311, 312-\>315, 317-\>319, 377, 394, 430, 443, 446-449, 455-458, 490-501, 574-575, 690-\>694, 700-743, 795, 814, 864, 877, 892, 897, 900-915, 948-\>950, 961, 965-1013, 1025-1043, 1054, 1068, 1082-1084, 1131-\>1134, 1140-1142, 1159-\>1163, 1202-\>1206, 1266-\>1294, 1374, 1390-1392, 1401, 1404-\>1437, 1410, 1433-1435, 1442, 1462-1463, 1465-\>1469, 1526-\>1528, 1532-\>1534, 1538-\>1542, 1546-\>1548, 1592, 1596, 1604, 1606, 1608, 1656, 1662-\>1668, 1673 |
| **TOTAL**                                                  | **8287** | **1475** | **2892** |  **537** | **79%** |           |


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