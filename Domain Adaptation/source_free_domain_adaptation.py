from tensorflow.keras.models import load_model
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error
from tensorflow.keras.callbacks import ReduceLROnPlateau
from sklearn.model_selection import KFold



# Assuming 'RSS_data_cross.csv' is in the specified path
path_data = '/export/livia/home/vision/Nmehregan/projects/Indoor-Localization/Data/Cross configuration/'


def read_data(data_name):
   data = pd.read_csv(path_data + data_name)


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
           sample_features.extend([power_readings[i, j * 2], power_readings[i, j * 2 + 1], receiver_positions[j, 0], receiver_positions[j, 1]])
       input_features.append(sample_features)


   input_features = np.array(input_features)
   y_tot = data[['x', 'y']].values


   return input_features, y_tot


def rearrange_data_Negar(In_data):
   rearranged_data = np.empty((In_data.shape[0], 4, 4))


   for i in range(In_data.shape[0]):
       sample = In_data[i]
       rearranged_data[i] = np.transpose(sample.reshape((4, 4)))


   return rearranged_data


input_features, y_tot_Target = read_data('RSS_data_cross.csv')
# input_features, y_tot_Target = read_data('RSS_data_square.csv')




def get_samples(dataZ, dataXY, n_samples):
   ix = np.random.randint(0, dataZ.shape[0], n_samples)
   Z = dataZ[ix]
   XY = dataXY[ix]
   return Z, XY


def data_aug_noise(dataZ):
   noise_ = np.random.normal(loc=0.0, scale=0.1, size=dataZ.shape)
   return dataZ + noise_



def update_teacher_model(teacher_model, student_model, alpha=0.999):
   teacher_weights = teacher_model.get_weights()
   student_weights = student_model.get_weights()


   new_teacher_weights = []
   for t_w, s_w in zip(teacher_weights, student_weights):
       new_w = alpha * t_w + (1 - alpha) * s_w
       new_teacher_weights.append(new_w)


   teacher_model.set_weights(new_teacher_weights)



def correction_sigma(std_,data_target,ZT_GT_,coff):
    mu_ ,sig_= np.mean(std_), np.std(std_)

    thr_ = mu_+coff*sig_
    confident_cl = data_target[std_<thr_]
   
    confident_clXY = ZT_GT_[std_<thr_]
   
    indices_unconf = np.where(std_ >= thr_)[0]

    knn = NearestNeighbors(n_neighbors=2, algorithm='auto')
    knn.fit(confident_cl.reshape((confident_cl.shape[0], -1)))
   
    for idx in range(len(indices_unconf)):
        distances, indices = knn.kneighbors(data_target[indices_unconf[idx]].reshape((1, -1)))
        weights = 1 / (distances + 1e-6)

        ZT_GT_[indices_unconf[idx]] = np.sum(weights * confident_clXY[indices]) / np.sum(weights)
   
    return ZT_GT_


   


def correction(teacher_model, data_target):
   outputs = []

   
   ZT_GT = teacher_model.predict(data_target,verbose=0)

   for _ in range(10):
       # predictions = teacher_model(data_target, training=True)
       data_target_noise=data_target+ np.random.normal(0, 0.1, data_target.shape)
       predictions=teacher_model.predict(data_target_noise,verbose=0)
       outputs.append(predictions)


   outputs = np.array(outputs)


   miu_x = ZT_GT[:,0]#np.mean(outputs[:, :, 0], axis=0)
   miu_y = ZT_GT[:,1]#np.mean(outputs[:, :, 1], axis=0)


   std_x = np.std(outputs[:, :, 0], axis=0)
   std_y = np.std(outputs[:, :, 1], axis=0)
   
   
   miu_x_cor =correction_sigma(std_x,data_target,miu_x,5)
     
   miu_y_cor = correction_sigma(std_y,data_target,miu_y,3)
   

   return data_target, np.transpose(np.vstack((miu_x_cor, miu_y_cor)))


def eval_Negar(Teacher_Model,X_,Label_,name_):
    # Make predictions on the test set using the Teacher model
   teacher_predictions = Teacher_Model.predict(X_,verbose=0)
   
   
    # Calculate Mean Absolute Error (MAE) separately for x and y
   mae_test_teacher_x = mean_absolute_error(Label_[:, 0], teacher_predictions[:, 0])
   mae_test_teacher_y = mean_absolute_error(Label_[:, 1], teacher_predictions[:, 1])
   
   
    # Print the MAE for x and y
   print(name_+ f"Mean Absolute Error (MAE) for x: {mae_test_teacher_x}")
   print(name_+ f"Mean Absolute Error (MAE) for y: {mae_test_teacher_y}")
   return




# Define the number of splits for cross-validation
n_splits = 5
alpha = 0.7
sigma_student = 0.1

kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

# Store the MAE for each fold
mae_x_scores = []
mae_y_scores = []

# Start cross-validation
for train_index, test_index in kf.split(input_features):
    # Split data
    X_train_tgt, X_test_tgt = input_features[train_index], input_features[test_index]
    y_train_tgt, y_test_tgt = y_tot_Target[train_index], y_tot_Target[test_index]
   
    X_train_cnn_Target = rearrange_data_Negar(X_train_tgt)
    X_test_cnn_Target = rearrange_data_Negar(X_test_tgt)
   
    # Reload models for each fold
    Student_Model = load_model('SourceModel.h5')
    Teacher_Model = load_model('SourceModel.h5')

    for iter_ in range(100):
        Target_, XY_ = correction(Teacher_Model, X_train_cnn_Target)
        Z_S_aug = Target_ + np.random.normal(0, sigma_student, X_train_cnn_Target.shape)
        # XY_= Teacher_Model.predict(X_train_cnn_Target,verbose=0)
        Student_Model.fit(Z_S_aug, XY_, epochs=1, batch_size=128, verbose=0)
        update_teacher_model(Teacher_Model, Student_Model, alpha)
   
    # Evaluate the model
    teacher_predictions = Teacher_Model.predict(X_test_cnn_Target, verbose=0)
    mae_x = mean_absolute_error(y_test_tgt[:, 0], teacher_predictions[:, 0])
    mae_y = mean_absolute_error(y_test_tgt[:, 1], teacher_predictions[:, 1])
   
    mae_x_scores.append(mae_x)
    mae_y_scores.append(mae_y)

    print(f"Fold completed. MAE for x: {mae_x}, MAE for y: {mae_y}")

# Calculate the average and standard deviation
mae_x_mean = np.mean(mae_x_scores)
mae_x_std = np.std(mae_x_scores)
mae_y_mean = np.mean(mae_y_scores)
mae_y_std = np.std(mae_y_scores)

print(mae_x_mean,mae_x_std)
print(mae_y_mean,mae_y_std)