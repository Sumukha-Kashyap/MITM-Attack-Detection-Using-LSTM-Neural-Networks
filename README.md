**🛡️ MITM Attack Detection Using LSTM Neural Networks**

A deep learning–based security model for real-time Man-in-the-Middle (MITM) attack detection using LSTM neural networks.
This project preprocesses network traffic, generates time-series sequences, handles class imbalance using SMOTE, and trains a robust LSTM model to classify malicious vs. benign traffic.

**🚀 Features**

Time-series modeling of network packets

LSTM-based attack detection

SMOTE for class balancing

Training/validation monitoring

Confusion matrix visualization

Precision, Recall, and F1-Score metrics

Early stopping & best-model checkpointing

**📁 Project Structure**
MITM-LSTM-Detection/
│-- final_cleaned_filtered_mim_data.csv
│-- best_model.keras
│-- main.py (your code)
│-- README.md

**📦 Tech Stack**

Python

TensorFlow / Keras

NumPy & Pandas

Scikit-learn

Imbalanced-Learn (SMOTE)

Matplotlib & Seaborn

**📊 Dataset**

This project expects a preprocessed CSV file named:

final_cleaned_filtered_mim_data.csv


with a target column:

label (0 = benign, 1 = MITM attack)


All other columns are treated as features.

**⚙️ Installation**
***1️⃣ Clone the repository***
git clone https://github.com/<username>/MITM-LSTM-Detection.git
cd MITM-LSTM-Detection

***2️⃣ Install dependencies***
pip install -r requirements.txt


(If requirements.txt does not exist, install manually using the list in the code.)

**▶️ Running the Project**
Execute the training script:
python main.py


The script performs:

Scaling

Sequence generation

SMOTE oversampling

LSTM model training

Saving best model

Evaluation & visualization

**🧠 Model Architecture**
Input (Time Steps × Features)
│
├── LSTM (50, return_sequences=True)
├── Dropout (0.2)
├── LSTM (50)
├── Dropout (0.2)
└── Dense (1, sigmoid)


Loss Function: Binary Crossentropy
Optimizer: Adam

**📈 Visualizations Generated**
✔️ Training vs Validation Loss
✔️ Training vs Validation Accuracy
✔️ Confusion Matrix Heatmap
✔️ Precision, Recall, F1-Score Bar Plot

These help monitor model performance and diagnose overfitting/underfitting.

**🧪 Evaluation Metrics**

The script prints:

Test Accuracy

Precision

Recall

F1-Score

Confusion Matrix

These are essential for assessing attack-detection reliability.

**📌 How It Works (Summary)**

Load dataset

Scale data using MinMaxScaler

Create sequential windows (time_steps=10)

Flatten and apply SMOTE to handle imbalance

Reshape to 3D for LSTM

Train/test split

Train LSTM with early stopping & checkpoint

Evaluate & visualize performance

**🛠️ Future Enhancements**

Real-time packet sniffing & live detection

Deployment using Flask/FastAPI

Model quantization for edge-device performance

Integration with SIEM tools for threat intelligence

**🤝 Contributing**

Contributions are welcome!

Fork the repo

Create a new branch

Commit your changes

Submit a pull request

**📄 License**

This project is open-source under the MIT License.

**🙌 Acknowledgements**

TensorFlow/Keras documentation

Imbalanced-learn for SMOTE

Scikit-learn evaluation utilities

