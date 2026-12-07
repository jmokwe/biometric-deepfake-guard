# Biometric Deepfake Guard

End-to-end facial biometric verification and deepfake detection system built with PyTorch, FaceNet, and Hugging Face Vision Transformers.

## Environment Setup
1. Create and activate a Python 3.11 virtual environment:
   ```bash
   py -3.11 -m venv venv
   .\venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the inference verification test:
   ```bash
   python test_inference.py
   ```

## Team

- Jerome Mokwe [ML & Environment Lead]
- Brianna Brooks [Integration Lead]
- Lilianna Martinez [Data & Evaluation Lead]


## Future Goals

a. Add more precision to the model. It can efficiently verify but needs further refining.  
b. Add more aestheticism to the prototype (e.g. color scheme, text, format, etc.)

## Models & Datasets Used

* **Face Detection (MTCNN):** Zhang, K., Zhang, Z., Li, Z., & Qiao, Y. (2016). *Joint Face Detection and Alignment using Multitask Cascaded Convolutional Networks*. IEEE Signal Processing Letters, 23(10), 1499–1503.
* **Face Verification (FaceNet / InceptionResnetV1):** Schroff, F., Kalenichenko, D., & Philbin, J. (2015). *FaceNet: A Unified Embedding for Face Recognition and Clustering*. CVPR 2015 Open Access Repository.
* **Pretraining Dataset (VGGFace2):** Cao, Q., Shen, L., Xie, W., Parkhi, O. M., Zisserman, A., Visual Geometry Group, Department of Engineering Science, & University of Oxford. (2018). *VGGFace2: A dataset for recognising faces across pose and age*. IEEE International Conference on Automatic Face & Gesture Recognition.
* **Deepfake Detection (`dima806/deepfake_vs_real_image_detection`):** Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. arXiv:2010.11929.
* **Evaluation Baseline (LFW):** Huang, G. B., Ramesh, M., Berg, T., & Learned-Miller, E. (2007). *Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments*. University of Massachusetts, Amherst, Technical Report 07-49.

