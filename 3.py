import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
import read_data as rd
from sklearn.svm import SVC
#defining standard scaler
from sklearn.preprocessing import StandardScaler


class MLModel:
    def __init__(self) -> None:
        pass

    def train(self, X, y):
        NotImplemented

    def predict(self, X):
        NotImplemented

class TextSeqModel(MLModel):
    def __init__(self) -> None:
        # Prepare the encoder and fit it on possible digits (0-9)
        self.encoder = OneHotEncoder(categories=[list(range(10))], sparse_output=False)
        self.encoder.fit(np.array(list(range(10))).reshape(-1, 1))
        self.model = XGBClassifier()

    def train(self, X, y):
        transformed_vectors = []
        for input_str in X:
            digits = np.array([int(char) for char in input_str]).reshape(-1, 1)
            one_hot_encoded = self.encoder.transform(digits)
            transformed_vectors.append(one_hot_encoded.flatten())  # Flatten for single vector
        X_transformed = np.array(transformed_vectors)
        self.model.fit(X_transformed, y)

    def predict(self, X):
        validation_vectors = []
        for input_str in X:
            digits = np.array([int(char) for char in input_str]).reshape(-1, 1)
            one_hot_encoded = self.encoder.transform(digits)
            validation_vectors.append(one_hot_encoded.flatten())  # Flatten for single vector
        X_transformed = np.array(validation_vectors)
        return self.model.predict(X_transformed)

class EmoticonModel(MLModel):
    def __init__(self) -> None:
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.model = SVC(kernel='linear', random_state=42)

    def preprocess(self, X):
        # Convert emoticons to Unicode values and pad the sequences
        X_unicode = [list(map(ord, seq)) for seq in X]  # Convert each emoticon to Unicode
        max_length = max(len(seq) for seq in X_unicode)
        X_padded = [seq + [0] * (max_length - len(seq)) for seq in X_unicode]
        return X_padded

    def train(self, X, y):
        # Preprocess the input emoticons (convert to Unicode and pad)
        X_unicode = self.preprocess(X)
        # One-hot encode the input data
        X_ohe = self.encoder.fit_transform(X_unicode)
        # Train the SVM model
        self.model.fit(X_ohe, y)

    def predict(self, X):
        # Preprocess the input emoticons (convert to Unicode and pad)
        X_unicode = self.preprocess(X)
        # One-hot encode using the same encoder as training
        X_ohe = self.encoder.transform(X_unicode)
        # Predict using the trained SVM model
        return self.model.predict(X_ohe)


    def train(self, X, y):
        # Preprocess the input emoticons (convert to Unicode and pad)
        X_unicode = self.preprocess(X)
        # One-hot encode the input data
        X_ohe = self.encoder.fit_transform(X_unicode)
        # Train the SVM model
        self.model.fit(X_ohe, y)

    def predict(self, X):
        # Preprocess the input emoticons (convert to Unicode and pad)
        X_unicode = self.preprocess(X)
        # One-hot encode using the same encoder as training
        X_ohe = self.encoder.transform(X_unicode)
        # Predict using the trained SVM model
        return self.model.predict(X_ohe)

class FeatureModel(MLModel):
    def __init__(self) -> None:
        self.model = SVC(kernel='rbf')
        self.scaler = StandardScaler()  # Initialize the scaler here
    
    def train(self, X, y):
        n_timesteps = X.shape[1]
        n_features = X.shape[2]

        train_feat_X_reshaped = X.reshape(X.shape[0], n_timesteps * n_features)

        train_feat_X_scaled = self.scaler.fit_transform(train_feat_X_reshaped)  # Use self.scaler

        self.model.fit(train_feat_X_scaled, y)
    
    def predict(self, X):
        n_timesteps = X.shape[1]
        n_features = X.shape[2]

        test_feat_X_reshaped = X.reshape(X.shape[0], n_timesteps * n_features)

        test_feat_X_scaled = self.scaler.transform(test_feat_X_reshaped)  # Use self.scaler

        return self.model.predict(test_feat_X_scaled)


class CombinedModel(MLModel):
    def __init__(self) -> None:
        # SVM with RBF kernel for the combined features
        self.model = SVC(kernel='rbf', random_state=42)
        self.scaler = StandardScaler()  # Initialize the scaler for combined features

        # Initialize separate models to handle transformations
        self.text_model = TextSeqModel()
        self.emoticon_model = EmoticonModel()
        self.feature_model = FeatureModel()

    def preprocess(self, X1, X2, X3, is_training=True):
        # Preprocess the text sequence data
        transformed_vectors_text = []
        for input_str in X1:
            digits = np.array([int(char) for char in input_str]).reshape(-1, 1)
            if is_training:
                one_hot_encoded = self.text_model.encoder.fit_transform(digits)
            else:
                one_hot_encoded = self.text_model.encoder.transform(digits)
            transformed_vectors_text.append(one_hot_encoded.flatten())  # Flatten for single vector
        X1_transformed = np.array(transformed_vectors_text)

        # Preprocess the emoticon data
        X2_unicode = self.emoticon_model.preprocess(X2)
        if is_training:
            X2_ohe = self.emoticon_model.encoder.fit_transform(X2_unicode)
        else:
            X2_ohe = self.emoticon_model.encoder.transform(X2_unicode)

        # Preprocess the feature data (reshape and scale)
        n_timesteps = X3.shape[1]
        n_features = X3.shape[2]
        X3_reshaped = X3.reshape(X3.shape[0], n_timesteps * n_features)

        if is_training:
            X3_scaled = self.feature_model.scaler.fit_transform(X3_reshaped)
        else:
            X3_scaled = self.feature_model.scaler.transform(X3_reshaped)

        return X1_transformed, X2_ohe, X3_scaled

    def train(self, X1, X2, X3, y):
        # Preprocess the input datasets (for training, so is_training=True)
        X1_transformed, X2_transformed, X3_transformed = self.preprocess(X1, X2, X3, is_training=True)

        # Combine the transformed datasets
        X_combined = np.hstack([X1_transformed, X2_transformed, X3_transformed])

        # Scale the combined features
        X_combined_scaled = self.scaler.fit_transform(X_combined)  # Use self.scaler

        # Train the SVM model
        self.model.fit(X_combined_scaled, y)

    def predict(self, X1, X2, X3):
        # Preprocess the input datasets (for prediction, so is_training=False)
        X1_transformed, X2_transformed, X3_transformed = self.preprocess(X1, X2, X3, is_training=False)

        # Combine the transformed datasets
        X_combined = np.hstack([X1_transformed, X2_transformed, X3_transformed])

        # Scale the combined features
        X_combined_scaled = self.scaler.transform(X_combined)  # Use self.scaler

        # Predict using the trained SVM model
        return self.model.predict(X_combined_scaled)



def save_predictions_to_file(predictions, filename):
    with open(filename, 'w') as f:
        for pred in predictions:
            f.write(f"{pred}\n")

if __name__ == '__main__':
    # Read datasets using read_data.py
    train_emoticon_X, train_emoticon_Y, test_emoticon_X, train_seq_X, train_seq_Y, test_seq_X, train_feat_X, train_feat_Y, test_feat_X = rd.read_data()    
    # Your trained models
    feature_model = FeatureModel()
    text_model = TextSeqModel()
    emoticon_model = EmoticonModel()
    best_model = CombinedModel()

    # Train your models
    print("traning text model...")
    text_model.train(train_seq_X, train_seq_Y)
    print("traning emoticon model...")
    emoticon_model.train(train_emoticon_X, train_emoticon_Y)
    print("traning feature model...")
    feature_model.train(train_feat_X, train_feat_Y)
    print("traning combined model...")
    best_model.train(train_seq_X, train_emoticon_X, train_feat_X, train_feat_Y)  # Assuming the label is the same for combined model

    # Predictions from your trained models
    print("predicting emoticon model...")
    pred_emoticons = emoticon_model.predict(test_emoticon_X)
    print("predicting feature model...")
    pred_feat = feature_model.predict(test_feat_X)
    print("predicting text model...")
    pred_text = text_model.predict(test_seq_X)
    print("predicting combined model...")
    pred_combined = best_model.predict(test_seq_X, test_emoticon_X, test_feat_X)

    # Saving prediction to text files
    save_predictions_to_file(pred_feat, "pred_deepfeat.txt")
    save_predictions_to_file(pred_emoticons, "pred_emoticon.txt")
    save_predictions_to_file(pred_text, "pred_textseq.txt")
    save_predictions_to_file(pred_combined, "pred_combined.txt")