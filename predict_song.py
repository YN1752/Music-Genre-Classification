import glob
import librosa
import torch
import torch.nn as nn
import numpy as np
import pickle
from model import MusicGenreNN
import sys
import warnings

# Suppress warning
warnings.filterwarnings('ignore')

# Initialize model
model = MusicGenreNN(40)
model.load_state_dict(torch.load("yash_model.pth", weights_only=True))
model.eval()

# Specify device for prediction
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load mean and standard deviation for scalarization
scaler = pickle.load(open("scaler.pkl","rb"))

# Class labels
labels = [genre.split("\\")[1] for genre in glob.glob("gtzan/*")]

def predict_genre(path):
    y, sr = librosa.load("test/"+path)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)  # Load audio file
    mean_mfcc = np.mean(mfcc.T, axis=0) # Calculate mean mfccs

    model.to(device)

    input = torch.tensor(scaler.transform(mean_mfcc.reshape(1, -1)), dtype=torch.float32).to(device) # Convert to Tensor and load it in GPU

    with torch.no_grad():
        predicted = labels[torch.argmax(model(input)).item()]

    print("Predicted: ", predicted)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_song.py path_to_audio_file")
    else:
        predict_genre(sys.argv[1])
