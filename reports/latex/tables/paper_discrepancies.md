**Internal-consistency register (needs author confirmation)**

| id | location | finding | severity |
|---|---|---|---|
| D-KNN3-1 | Table 3 vs Fig. 11 | 48/48 printed cells reproduced. Each binary matrix covers 800 images, i.e. all 800 images, not a held-out test split (expected ~80 at 10%). | high |
| D-KNN3-2 | p15 narrative / Table samples avg | The figure equals sum(TP)/N = 652/800 = 0.8150, the multilabel 'samples avg' recall. Only 758 of 800 images received any positive prediction, so the KNN was scored as eight one-vs-rest problems, not as an eight-class classifier. | high |
| D-KNN10-1 | Table 4 vs Fig. 11 | 48/48 printed cells reproduced. Each binary matrix covers 800 images, i.e. all 800 images, not a held-out test split (expected ~80 at 10%). | high |
| D-KNN10-2 | p15 narrative / Table samples avg | The figure equals sum(TP)/N = 584/800 = 0.7300, the multilabel 'samples avg' recall. Only 676 of 800 images received any positive prediction, so the KNN was scored as eight one-vs-rest problems, not as an eight-class classifier. | high |
| D-F12-custom_cnn | Fig. 12 panel w vs Table 5 / narrative | 318/320 = 0.9938. Cohort is 320 images (row sums [43, 37, 42, 46, 36, 43, 30, 43]). Narrative value 100.0% does not match. | high |
| D-F12-vgg19 | Fig. 12 panel u vs Table 5 / narrative | 265/320 = 0.8281. Cohort is 320 images (row sums [43, 37, 42, 46, 36, 43, 30, 43]). Narrative value 93.5% does not match. | medium |
| D-F12-vgg16 | Fig. 12 panel v vs Table 5 / narrative | 266/320 = 0.8313. Cohort is 320 images (row sums [43, 37, 42, 46, 36, 43, 30, 43]). Narrative value 93.0% does not match. | medium |
| D-F12-VGG-SIM | Fig. 12 panels (u), (v) | 5 of 8 rows are identical between VGG19 and VGG16. Possible for two similar networks, but worth confirming that the panels come from different runs. | low |
| D-COHORT | Tables 3, 4, 6; p6 split | 10% test = 80 images, 20% validation = 160. Table 6 supports sum to 320; Tables 3-4 to 800. Neither 320 nor 800 is a 10% split of 800, so the evaluated cohort for each table needs to be stated. | high |
| D-ATT-hybrid-99.87 | hybrid 99.87% (p18, p24) | Printable by rounding for n in [800]; by truncation for n in [800]. The cohort behind this figure must be stated. | high |
| D-ATT-Table-99.8 | Table 8 full model 99.8% | Printable by rounding for n in [800]; by truncation for n in [800]. The cohort behind this figure must be stated. | high |
| D-ATT-Table-98.6 | Table 8 +Attention 98.6% | Printable by rounding for n in [800]; by truncation for n in [800]. The cohort behind this figure must be stated. | high |
| D-ATT-Table-97.2 | Table 8 +Color Space 97.2% | Printable by rounding for n in [320, 800]; by truncation for n in [800]. The cohort behind this figure must be stated. | medium |
| D-ATT-Table-95.6 | Table 8 +Augmentation 95.6% | Printable by rounding for n in [160, 320, 800]; by truncation for n in [160, 320, 800]. The cohort behind this figure must be stated. | medium |
| D-ATT-Table-93.1 | Table 8 baseline 93.1% | Printable by rounding for n in [160, 320, 800]; by truncation for n in [160, 320, 800]. The cohort behind this figure must be stated. | medium |
| D-ATT-EfficientNet-B7-94.7 | EfficientNet-B7 94.7% (p17) | Printable by rounding for n in [320, 800]; by truncation for n in [800]. The cohort behind this figure must be stated. | medium |
| D-ATT-VGG19-93.5 | VGG19 93.5% (p17) | Printable by rounding for n in [800]; by truncation for n in [800]. The cohort behind this figure must be stated. | high |
| D-ATT-KNN-81.5 | KNN k=3 81.5% (p15) | Printable by rounding for n in [800]; by truncation for n in [320, 800]. The cohort behind this figure must be stated. | high |
| D-CLASSES | p6 vs Tables 3-6, Fig. 12 | Acquisition lists 6 classes; all results use 8 (adds Healthy, Cutting Weevil). p20 also says 'all six disease classes'. | high |
| D-SPLIT | p6/p17 vs p11 Eq. (1)-(2) | Algorithm section defines a 75/25 train/validation split with no test set. | medium |
| D-T5-CNN | Abstract, p17 vs Table 5 | Table 5 prints test accuracy 0.99; Fig. 12(w) gives 318/320. | high |
| D-T5-NARR | p15-17 vs Table 5 | Table 5 test accuracy: AlexNet 0.99, EfficientNet-B7 0.98, VGG19 0.82, VGG16 0.83. Narrative and table disagree for all four. | high |
| D-T5-LOSS | Table 5 | Categorical cross-entropy 1.30 means a mean true-class probability near exp(-1.30) = 0.27, which is hard to reconcile with 99% accuracy unless the loss is a different quantity (e.g. label smoothing or a summed loss). Same for EfficientNet-B7. | medium |
| D-T9 | Table 9 | Accuracies printed as '97.x', '98.x', '99.x'; the '+Color Space' row has an × in the accuracy column. | high |
| D-T8-BACKBONE | Table 8 | Rows start from 'Baseline CNN' and end at '+LSTM (Full Model)', i.e. the chain switches from the custom CNN to the EfficientNet-B7 hybrid. Each step changes more than one thing. | medium |
| D-FIG13-ROC | p20 | Fig. 13 shows training curves; no ROC figure is printed. | medium |
| D-FIG13-EPOCHS | Fig. 13 vs Table 10 | Panels show 10-12 epochs and validation loss is lowest at the last plotted epoch in every panel, so training stopped while validation loss was still falling. | medium |
| D-GRID | p13, Fig. 8 | Feature map is 17x17x2560 (ceil(528/32)); this repository aligns it to 16x16 by adaptive average pooling and records the choice. | low |
| D-RESIZE | p6 vs p12 | The hybrid is specified with a 528x528 input. | low |
| D-NAME | p18, p24 | p18 lists 'TumorSageNet and Hybrid' as two models; the conclusion uses TumorSageNet for the hybrid. The name of the 100% model is ambiguous. | medium |
| D-FIG6-SIZE | Fig. 6 vs p6 | Plotted images span about 320x240 px. Needs the authors' explanation of the preprocessing that produced them. | medium |
| D-PROVENANCE | Data acquisition | The eight class names match the public MangoLeafBD dataset (Ahmed et al., Data in Brief 47:108941, 2023; 240x320 px; orchards in Dhaka, Savar, Rajbari, Nilphamari). Overlap is NOT established; the authors should state whether any images derive from it. | medium |
| D-T7 | Table 7 vs p18 | Table 7 prints 'High' for LeafNet. | low |
| D-RESNET | p18 | ResNet50 appears only in prose; no table or training setting reports it. | low |
