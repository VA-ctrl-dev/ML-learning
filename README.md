# Machine Learning

Machine learning is a branch of AI that is used  to make ai models that learn from data. 

## Types of models we can make by machine learning:
1. Numerical data Classification models
2. Regression models
3. Image/video classification models
4. Image/video generation models
5. LLMs

## Types of machine learning methods
               Machine learning
                      |
         ----------------------------
         |            |             |
    Supervised  Unsupervised  Reinforcement
     Learning     Learning      Learning

### Supervised Learning 
Supervised Learning is a type of machine learning in which the model is trained on a data with the output given with input and model uses mathematical algorithms to find patterns in inputs and their respective outputs.

### Unsupervised Learning 
Unsupervised Learning is a type of machine learning in which the model is trained on a data with inputs without labels and the classify the inputs by their features and gives labels to them by itself. 

### Reinforcement Learning 
Reinforcement Learning is a type of machine learning in which model is trained in an environment and it learns how to interact with the environment and learn from its mistakes. 

# Deep Learning: One that powers mordern AI
When we move to tasks like image classification and text generation, the normal statistical machine learning algorithms fail and we need to take help of deep learning. It is a subdomain of machine learning in which the model is a neural network, containing some weights and neurons, that have the capability to learn complex patterns for tasks like image classification. Let's dive deep into this. 

## Types of neural networks:
1. RNNs
2. FFNs
3. CNNs
4. Transformers(LLMs)

### FFN
It is a type of neural network in which information flows in only one direction--from input layer to middle layers to output layer. 

### RNN
It is a type of neural network in which the output depends upon both the input and the hidden state to compute the next hidden state. 

### CNN
It is a type of neural network which uses convolution to find patterns in image/video data. 

### Transformers
It is a widely used to process text data and to make GPT models like gemini, gpt-2, claude, etc. 
It uses a completely different architecture to do tasks. 

The architecture is given 👇:

       Token embeddings
               |
      Position embeddings
               |
         Head Attention
               |
          MLP layers
               |
          normalization
               |
            softmax

To explore this architecture in detail, visit page: https://arxiv.org/pdf/1706.03762

# Repository details
This repository will provide you hands on projects with full Description which will help you learn Machine Learning in an more interesting way. 

## Here's how to get started
Install git in your desktop and then run these commands in your terminal:

```bash
git clone [https://github.com/VA-crtl-dev/ML-learning.git](https://github.com/VA-crtl-dev/ML-learning.git)
cd ml-learning-hub
python -m venv .venv
source .venv/bin/activate
```

This will clone this repository in your desktop.

## Pre-Requirements
Install the requirements in the virtual environment from the requirements. txt:

```bash
pip install -r requirements.txt
```


## Architecture details of the repository
This is architecture of the repository: 

```text
ML-learning/
|——— README.md
|——— requirements.txt
|——— Scikit-Learn/
|     |——— student_success_predictor.py
|     |——— CV.py
|——— Deep Learning/
|     |——— Basics_of_tensor_operations.py
|     |——— FFN.py
|     |——— RNN.py
|     |——— CNN.py
|     |——— LLMs/
|          |——— Tokenization.md
|          |——— Architecture_LLM.md
|          |——— LLM project/
|               |——— Tokenizer.py
|               |——— Data_preparation.py
|               |——— LLM.py
|               |——— Generation_loop.md
|               |——— Generation_loop.py
```
