
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Input, Flatten, Conv1D
from tensorflow.keras.metrics import MeanAbsoluteError
from tensorflow.keras import layers
from sklearn.metrics import mean_absolute_error
import random
import os
#random.seed(42)
#np.random.seed(42) 
#tf.random.set_seed(42)
#os.environ['PYTHONHASHSEED'] = '42'

# Load and preprocess the data
def preprocess_data(data):
   X_rx0 = data[['Py0', 'Pz0', 'rx0_x', 'rx0_y']].values
   X_rx1 = data[['Py1', 'Pz1', 'rx1_x', 'rx1_y']].values
   X_rx2 = data[['Py2', 'Pz2', 'rx2_x', 'rx2_y']].values
   X_rx3 = data[['Py3', 'Pz3', 'rx3_x', 'rx3_y']].values
   
   num_samples = X_rx0.shape[0]
   num_receivers = 4
   
   receiver_positions = np.array([
       [X_rx0[0, 2], X_rx0[0, 3]],
       [X_rx1[0, 2], X_rx1[0, 3]],
       [X_rx2[0, 2], X_rx2[0, 3]],
       [X_rx3[0, 2], X_rx3[0, 3]]
   ])
   
   power_readings = np.concatenate((X_rx0[:, 0:2], X_rx1[:, 0:2], X_rx2[:, 0:2], X_rx3[:, 0:2]), axis=1)
   
   input_features = []
   for i in range(num_samples):
       sample_features = []
       for j in range(num_receivers):
           sample_features.extend([power_readings[i, j*2], power_readings[i, j*2 + 1], receiver_positions[j, 0], receiver_positions[j, 1]])
       input_features.append(sample_features)
   
   input_features = np.array(input_features)
   y_tot = data[['x', 'y']].values
   
   return train_test_split(input_features, y_tot, test_size=0.2, random_state=42)


# Preprocess target data (cross and square)
def preprocess_target_data(data):
   X_rx0 = data[['Py0', 'Pz0', 'rx0_x', 'rx0_y']].values
   X_rx1 = data[['Py1', 'Pz1', 'rx1_x', 'rx1_y']].values
   X_rx2 = data[['Py2', 'Pz2', 'rx2_x', 'rx2_y']].values
   X_rx3 = data[['Py3', 'Pz3', 'rx3_x', 'rx3_y']].values
   
   num_samples = X_rx0.shape[0]
   num_receivers = 4
   
   receiver_positions = np.array([
       [X_rx0[0, 2], X_rx0[0, 3]],
       [X_rx1[0, 2], X_rx1[0, 3]],
       [X_rx2[0, 2], X_rx2[0, 3]],
       [X_rx3[0, 2], X_rx3[0, 3]]
   ])
   
   power_readings = np.concatenate((X_rx0[:, 0:2], X_rx1[:, 0:2], X_rx2[:, 0:2], X_rx3[:, 0:2]), axis=1)
   
   input_features = []
   for i in range(num_samples):
       sample_features = []
       for j in range(num_receivers):
           sample_features.extend([power_readings[i, j*2], power_readings[i, j*2 + 1], receiver_positions[j, 0], receiver_positions[j, 1]])
       input_features.append(sample_features)
   
   input_features = np.array(input_features)
   y_tot = data[['x', 'y']].values
   
   return input_features, y_tot

# Reshape the data to (num_samples, 4, 4) for Conv1D
def rearrange_data_Negar(In_data):
   rearranged_data = np.empty((In_data.shape[0], 4, 4))
   for i in range(In_data.shape[0]):
       sample = In_data[i]
       rearranged_data[i] = sample.reshape((4, 4))
   return rearranged_data



# Load the target datasets 
file_path_ceiling = '/export/livia/home/vision/Nmehregan/projects/Indoor-Localization/Data/ceiling_data/RSS_data.csv' 
file_path_cross = '/export/livia/home/vision/Nmehregan/projects/Indoor-Localization/Data/Cross configuration/RSS_data_cross.csv'
file_path_square = '/export/livia/home/vision/Nmehregan/projects/Indoor-Localization/Data/Square configuration/RSS_data_square.csv'

data_ceiling = pd.read_csv(file_path_ceiling)
data_cross = pd.read_csv(file_path_cross)
data_square = pd.read_csv(file_path_square)


# Preprocess the ceiling data
X_train, X_test, y_train, y_test = preprocess_data(data_ceiling)

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# (samples, 4, 4)
X_train_cnn = rearrange_data_Negar(X_train)
X_test_cnn = rearrange_data_Negar(X_test)


# Preprocess the target datasets
X_cross, y_cross = preprocess_target_data(data_cross)
X_square, y_square = preprocess_target_data(data_square)


# Scale the target datasets
X_cross = scaler.transform(X_cross)
X_square = scaler.transform(X_square)


# Reshape for Conv1D
X_cross_cnn = rearrange_data_Negar(X_cross)
X_square_cnn = rearrange_data_Negar(X_square)




# Load the pre-trained model
custom_objects = {'mae': MeanAbsoluteError()}
model = tf.keras.models.load_model('SourceModel.h5', custom_objects=custom_objects)


# Define the input layer based on the 3D shape required by Conv1D
input_shape = (4, 4)  # 4 steps and 4 features
input_layer = Input(shape=input_shape)


# Adjust the Feature Extractor (FE)
FE_layers = model.layers[:-3]  # Assuming this includes Conv1D layers and Flatten
x = input_layer
for layer in FE_layers:
   x = layer(x)
FE = Model(inputs=input_layer, outputs=x)


# Define the Regression (RE) part (output layers)
input_RE = Input(shape=FE.output_shape[1:])
x = input_RE
for layer in model.layers[-3:]:  # The last 3 layers of the original model
   x = layer(x)
RE = Model(inputs=input_RE, outputs=x)

# Define the Discriminator (D)
def build_discriminator(input_shape):
   model = Sequential()
   model.add(Dense(128, activation='relu', input_shape=input_shape))
   # model.add(Dropout(0.5))
   # model.add(Dense(256, activation='relu'))
   # model.add(Dense(128, activation='relu'))
   model.add(Dense(64, activation='relu'))
   # model.add(Dropout(0.5))
   model.add(Dense(1, activation='sigmoid'))  # Binary output: source (0) or target (1)
   return model

discriminator_input_shape = FE.output_shape[1:]  # Remove batch dimension
D = build_discriminator(discriminator_input_shape)

# Define Network1
def Network1(FE, RE):
    FE.trainable = True
    RE.trainable = True
    Input = layers.Input(shape=FE.input_shape[1:])
    F = FE(Input)
    out = RE(F)
    model = Model(inputs=Input, outputs=out)
    model.compile(optimizer='adam', loss='mae')
    return model

# Define Network2
def Network2(FE, D):
    D.trainable = False
    FE.trainable = True
    Input = layers.Input(shape=FE.input_shape[1:])
    F = FE(Input)
    out = D(F)
    model = Model(inputs=Input, outputs=out)
    model.compile(optimizer='adam', loss='binary_crossentropy', loss_weights=[-1])
    return model

# Define NetworkD
def NetworkD(FE, D):
    FE.trainable = False
    D.trainable = True
    Input = layers.Input(shape=FE.input_shape[1:])
    F = FE(Input)
    out = D(F)
    model = Model(inputs=Input, outputs=out)
    model.compile(optimizer='adam', loss='binary_crossentropy')
    return model

# Initialize models
model1 = Network1(FE, RE)
model2 = Network2(FE, D)
model3 = NetworkD(FE, D)

B = 64  # Batch size
epochs = 100  # Number of epochs

for epoch in range(epochs):
   
   
    # print(f"\nEpoch {epoch+1}/{epochs}")
   
    # Step 1: Take source batch
    idx_s = np.random.randint(0, X_train_cnn.shape[0], B)
    Z_s_batch = X_train_cnn[idx_s]
    x_s_batch = y_train[idx_s, 0]
    y_s_batch = y_train[idx_s, 1]
   
    # Step 2: Train model1 (Regression)
    loss1 = model1.train_on_batch(Z_s_batch, np.vstack([x_s_batch, y_s_batch]).T)
    print(f"  Model1 (Regression) - Loss: {loss1:.4f}")
    for ite in range(5):
        # Step 3: Stack source and target batches for discriminator
        idx_t = np.random.randint(0, X_cross_cnn.shape[0], B)
        Z_t_batch = X_cross_cnn[idx_t]
   
        I_M2 = np.vstack([Z_s_batch, Z_t_batch])  # Stack source and target
        O_M2 = np.vstack([np.ones((B, 1)), np.zeros((B, 1))])  # Labels: 1 for source, 0 for target
   
        # Step 4: Train model2 (Feature Extractor + Discriminator) and model3 (Discriminator)
        loss2 = model2.train_on_batch(I_M2, O_M2)
   

        print(f"  Model2 (Feature Extractor + Discriminator) - Loss: {loss2:.4f}")
   
    loss3 = model3.train_on_batch(I_M2, O_M2)
    print(f"  Model3 (Discriminator) - Loss: {loss3:.4f}")

# Function to evaluate performance on a test set
def evaluate_model(FE, RE, X_test, y_test):
   
    # Predict using the Feature Extractor and Regression model
    predictions = RE.predict(FE.predict(X_test))
   
    # Extract predicted x and y values
    y_pred_x = predictions[:, 0]
    y_pred_y = predictions[:, 1]
   
    # Extract true x and y values
    y_true_x = y_test[:, 0]
    y_true_y = y_test[:, 1]
   
    # Calculate MAE for x and y
    mae_x = mean_absolute_error(y_true_x, y_pred_x)
    mae_y = mean_absolute_error(y_true_y, y_pred_y)
   
    return mae_x, mae_y

# Evaluate the model on the cross configuration test data
X_test_cross, _, y_test_cross, _ = preprocess_data(data_cross)
X_test_cross = scaler.transform(X_test_cross)
X_test_cross_cnn = rearrange_data_Negar(X_test_cross)

mae_x_cross, mae_y_cross = evaluate_model(FE, RE, X_test_cross_cnn, y_test_cross)

# Evaluate the model on the square configuration test data
X_test_square, _, y_test_square, _ = preprocess_data(data_square)
X_test_square = scaler.transform(X_test_square)
X_test_square_cnn = rearrange_data_Negar(X_test_square)

mae_x_square, mae_y_square = evaluate_model(FE, RE, X_test_square_cnn, y_test_square)

print(f"MAE for cross configuration - x: {mae_x_cross:.4f}, y: {mae_y_cross:.4f}")
print(f"MAE for square configuration - x: {mae_x_square:.4f}, y: {mae_y_square:.4f}")