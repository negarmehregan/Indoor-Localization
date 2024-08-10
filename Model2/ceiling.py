import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, Flatten, Activation, Add, Input, MaxPooling1D, GlobalAveragePooling1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model
from tensorflow.keras import optimizers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import ReduceLROnPlateau

# Load the data
data = pd.read_csv('/export/livia/home/vision/Nmehregan/projects/Indoor-Localization/Data/ceiling_data/RSS_data.csv')

# Vectors for each receiver
X_rx0 = data[['Py0', 'Pz0', 'rx0_x', 'rx0_y']].values
X_rx1 = data[['Py1', 'Pz1', 'rx1_x', 'rx1_y']].values
X_rx2 = data[['Py2', 'Pz2', 'rx2_x', 'rx2_y']].values
X_rx3 = data[['Py3', 'Pz3', 'rx3_x', 'rx3_y']].values

num_samples = X_rx0.shape[0]
num_receivers = 4

# Receiver positions (assuming they are fixed and known)
receiver_positions = np.array([
    [X_rx0[0, 2], X_rx0[0, 3]],
    [X_rx1[0, 2], X_rx1[0, 3]],
    [X_rx2[0, 2], X_rx2[0, 3]],
    [X_rx3[0, 2], X_rx3[0, 3]]
])

power_readings = np.concatenate((X_rx0[:, 0:2], X_rx1[:, 0:2], X_rx2[:, 0:2], X_rx3[:, 0:2]), axis=1)
Channel_info = np.concatenate((X_rx0[:, 4:5], X_rx1[:, 4:5], X_rx2[:, 4:5], X_rx3[:, 4:5]), axis=1)

# Create input features by combining power readings with corresponding receiver positions
input_features = []
for i in range(num_samples):
    sample_features = []
    for j in range(num_receivers):
        sample_features.extend([power_readings[i, j*2], power_readings[i, j*2 + 1], receiver_positions[j, 0], receiver_positions[j, 1]])
    input_features.append(sample_features)

input_features = np.array(input_features)

# Ground truth
y_tot = data[['x', 'y']].values

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(input_features, y_tot, test_size=0.2, random_state=42)

scaler = MinMaxScaler() #StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

def rearrange_data_Negar(In_data):
    rearranged_data = np.empty((In_data.shape[0], 4, 4))
    for i in range(In_data.shape[0]):
        sample = In_data[i]
        rearranged_data[i] = np.transpose(sample.reshape((4, 4)))
    return rearranged_data

# Reshape input for Conv1D (samples, timesteps, features)
X_train_cnn = rearrange_data_Negar(X_train)
X_test_cnn = rearrange_data_Negar(X_test)

# Build the CNN model
model_cnn = Sequential([
    Conv1D(64, kernel_size=2, activation='relu', input_shape=(X_train_cnn.shape[1], X_train_cnn.shape[2])),
    Dropout(0.2),
    Conv1D(128, kernel_size=2, activation='relu'),
    Dropout(0.2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(2)  # Output layer with 2 neurons (x0, y0)
])

# Compile the CNN model
model_cnn.compile(optimizer=optimizers.Adam(learning_rate=0.001), loss='mae')

# Define early stopping
early_stopping = EarlyStopping(monitor='val_loss', patience=40, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.8, patience=20, min_lr=0.0000001)

# Train the CNN model
history_cnn = model_cnn.fit(X_train_cnn, y_train, epochs=800, batch_size=32, validation_split=0.2, verbose=1, callbacks=[early_stopping, reduce_lr])

# Create directory if it doesn't exist
output_dir = 'ceiling_2'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Plot the training and validation loss for CNN
plt.figure(figsize=(10, 5))
plt.plot(history_cnn.history['loss'], label='Training Loss')
plt.plot(history_cnn.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss per Epoch (CNN)')
plt.savefig(os.path.join(output_dir, 'training_validation_loss_per_epoch_cnn.png'))
plt.show()

# Predictions for CNN
pred_train_cnn = model_cnn.predict(X_train_cnn)
pred_test_cnn = model_cnn.predict(X_test_cnn)

# Calculate MAE for CNN
mae_train_cnn_x = mean_absolute_error(y_train[:, 0], pred_train_cnn[:, 0])
mae_train_cnn_y = mean_absolute_error(y_train[:, 1], pred_train_cnn[:, 1])
mae_test_cnn_x = mean_absolute_error(y_test[:, 0], pred_test_cnn[:, 0])
mae_test_cnn_y = mean_absolute_error(y_test[:, 1], pred_test_cnn[:, 1])

# Histogram of absolute errors
AE_Test_X = np.abs(y_test[:, 0] - pred_test_cnn[:, 0])
AE_Test_Y = np.abs(y_test[:, 1] - pred_test_cnn[:, 1])

# Remove outliers with a specified threshold
thr_X = np.mean(AE_Test_X) + 2 * np.std(AE_Test_X)
thr_Y = np.mean(AE_Test_Y) + 2 * np.std(AE_Test_Y)

X_test_cnn_new = X_test_cnn[(AE_Test_X < thr_X) & (AE_Test_Y < thr_Y)]
pred_test_cnn_new = model_cnn.predict(X_test_cnn_new)
y_test_new = y_test[(AE_Test_X < thr_X) & (AE_Test_Y < thr_Y)]

# Calculate distances
d_real = np.sqrt(y_test_new[:, 0] ** 2 + y_test_new[:, 1] ** 2)
d_pred = np.sqrt(pred_test_cnn_new[:, 0] ** 2 + pred_test_cnn_new[:, 1] ** 2)

mae_test_cnn_x_new = mean_absolute_error(y_test_new[:, 0], pred_test_cnn_new[:, 0])
mae_test_cnn_y_new = mean_absolute_error(y_test_new[:, 1], pred_test_cnn_new[:, 1])

# Histogram of absolute errors after removing outliers
AE_Test_X_new = np.abs(y_test_new[:, 0] - pred_test_cnn_new[:, 0])
AE_Test_Y_new = np.abs(y_test_new[:, 1] - pred_test_cnn_new[:, 1])
AE_Test_d_new = np.abs(d_real - d_pred)

mae_x_mean = np.mean(AE_Test_X_new)
mae_y_mean = np.mean(AE_Test_Y_new)
mae_d_mean = np.mean(AE_Test_d_new)
percentage_d_errors = len(AE_Test_d_new[AE_Test_d_new < 1]) / len(AE_Test_d_new) * 100

print('MAE_X = ', mae_x_mean)
print('MAE_Y = ', mae_y_mean)
print('MAE_d = ', mae_d_mean)
print('Percentage of d errors < 1 meter:', percentage_d_errors)

# Save the results to a file
with open(os.path.join(output_dir, 'results.txt'), 'w') as f:
    f.write(f'MAE_X = {mae_x_mean}\n')
    f.write(f'MAE_Y = {mae_y_mean}\n')
    f.write(f'MAE_d = {mae_d_mean}\n')
    f.write(f'Percentage of d errors < 1 meter: {percentage_d_errors}\n')

# Plot histogram of absolute errors in x after removing outliers
plt.figure(figsize=(12, 6))
plt.hist(AE_Test_X_new, bins=20, density=True, color='blue', alpha=0.7)
plt.xlabel('Absolute Error (x)')
plt.ylabel('Density')
plt.title('Histogram of Absolute Errors in x (CNN)')
plt.savefig(os.path.join(output_dir, 'cnn_absolute_errors_x_histogram.png'))
plt.show()

# Plot histogram of absolute errors in y after removing outliers
plt.figure(figsize=(12, 6))
plt.hist(AE_Test_Y_new, bins=20, density=True, color='green', alpha=0.7)
plt.xlabel('Absolute Error (y)')
plt.ylabel('Density')
plt.title('Histogram of Absolute Errors in y (CNN)')
plt.savefig(os.path.join(output_dir, 'cnn_absolute_errors_y_histogram.png'))
plt.show()

# Plot histogram of absolute errors in d after removing outliers
plt.figure(figsize=(12, 6))
plt.hist(AE_Test_d_new, bins=20, density=True, color='blue', alpha=0.7)
plt.xlabel('Absolute Error (d)')
plt.ylabel('Density')
plt.title('Histogram of Absolute Errors in d (CNN)')
plt.savefig(os.path.join(output_dir, 'cnn_absolute_errors_d_histogram.png'))
plt.show()

print('Percentage of d errors < 1 meter:', len(AE_Test_d_new[AE_Test_d_new < 1]) / len(AE_Test_d_new) * 100)
