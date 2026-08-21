# Pre-trained Image Classifier to Identify Dog Breeds

This project uses pre-trained convolutional neural network (CNN) architectures to classify pet images and compare their predictions with labels derived from image filenames. The goal is to determine which model best distinguishes dogs from non-dogs and which model performs best at identifying dog breeds.

The project was completed as part of Udacity's AWS AI & ML Scholars / Future AWS AI Programmer coursework. The CNN classifier and supporting starter files were provided by Udacity; the project work focuses on implementing the Python data-processing, evaluation, and reporting pipeline.

## Project Objectives

1. Identify which images contain dogs and which do not.
2. Correctly classify the breed for images that contain dogs.
3. Compare ResNet, AlexNet, and VGG.
4. Consider the tradeoff between classification accuracy and runtime.

## Implemented Components

- Command-line argument parsing with `argparse`
- Pet-label extraction from image filenames
- Image classification with a supplied pre-trained CNN classifier
- Dog vs. non-dog label checking using `dognames.txt`
- Accuracy and summary-statistic calculations
- Formatted reporting of results and misclassifications
- Batch evaluation for ResNet, AlexNet, and VGG
- A second experiment using four uploaded images

## Results on the 40 Provided Pet Images

| Model | Dog Accuracy | Non-Dog Accuracy | Breed Accuracy | Overall Label Match |
| --- | ---: | ---: | ---: | ---: |
| ResNet | 100.0% | 90.0% | 90.0% | 82.5% |
| AlexNet | 100.0% | 100.0% | 80.0% | 75.0% |
| VGG | 100.0% | 100.0% | 93.3% | 87.5% |

VGG produced the strongest overall result on the provided dataset because it achieved 100% dog accuracy, 100% non-dog accuracy, and the highest dog-breed accuracy at 93.3%.

## Uploaded Image Experiment

The uploaded-image test used four images:

- `Dog_01.jpg`
- `Dog_02.jpg`, a transformed version of the same dog image
- `Cat_01.jpg`
- `Coffee_mug_01.jpg`

ResNet classified both dog images as Chihuahua and correctly treated them as dogs. AlexNet and VGG classified both as Dingo, which was not counted as a dog by the provided dog-name lookup file. All three models correctly treated the cat and coffee mug as non-dogs. For this small custom test, ResNet performed best.

The full written answers are saved in `check_images.txt`.

## Repository Structure

```text
.
├── check_images.py
├── get_input_args.py
├── get_pet_labels.py
├── classify_images.py
├── adjust_results4_isadog.py
├── calculates_results_stats.py
├── print_results.py
├── classifier.py
├── print_functions_for_lab_checks.py
├── test_classifier.py
├── dognames.txt
├── imagenet1000_clsid_to_human.txt
├── pet_images/
├── uploaded_images/
├── run_models_batch.sh
├── run_models_batch_uploaded.sh
├── resnet_pet-images.txt
├── alexnet_pet-images.txt
├── vgg_pet-images.txt
├── resnet_uploaded-images.txt
├── alexnet_uploaded-images.txt
├── vgg_uploaded-images.txt
└── check_images.txt
```

## Running the Project

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Run a single model, for example VGG:

```bash
python check_images.py --dir pet_images/ --arch vgg --dogfile dognames.txt
```

Run all three models on the provided 40-image dataset:

```bash
sh run_models_batch.sh
```

Run all three models on the four custom uploaded images:

```bash
sh run_models_batch_uploaded.sh
```

The batch scripts write model outputs to `.txt` result files in the repository root.

## Main Takeaway

For the provided 40-image dataset, VGG was the best architecture because it combined perfect dog/non-dog recognition with the highest breed-classification accuracy. The custom four-image experiment showed that model behavior can vary on new inputs, with ResNet performing best on that small test set.
