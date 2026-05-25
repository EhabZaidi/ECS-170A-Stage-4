import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))


from local_code.stage_4_code.Dataset_Loader import Dataset_Loader
from local_code.stage_4_code.Method_LSTM_Classification import Method_LSTM_Classification
from local_code.stage_1_code.Result_Saver import Result_Saver
#from local_code.stage_1_code.Setting_KFold_CV import Setting_KFold_CV
from local_code.stage_4_code.Setting_Train_Test import Setting_Train_Test
from local_code.stage_4_code.Evaluate_Accuracy import Evaluate_Accuracy
import numpy as np
import torch

#---- Multi-Layer Perceptron script ----
if 1:
    #---- parameter section -------------------------------
    np.random.seed(2)
    torch.manual_seed(2)
    #------------------------------------------------------

    # ---- objection initialization setction ---------------
    data_obj = Dataset_Loader('Stage 4 Text Classification', '')
    data_obj.dataset_source_folder_path = 'data/stage_4_data/stage_4_data/'
    data_obj.dataset_source_file_name = 'text_classification'

    method_obj = Method_LSTM_Classification('LSTM for Text Classification', '')

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = 'result/stage_4_result/LSTM_Classification_'
    result_obj.result_destination_file_name = 'prediction_result'

    #setting_obj = Setting_KFold_CV('k fold cross validation', '')
    setting_obj = Setting_Train_Test('train test setting', '')
    # in_Test_Split('train test split', '')

    evaluate_obj = Evaluate_Accuracy('metrics', '')
    # ------------------------------------------------------

    # ---- running section ---------------------------------
    print('************ Start ************')
    setting_obj.prepare(data_obj, data_obj, method_obj, result_obj, evaluate_obj)
    #setting_obj.print_setup_summary()
    mean_score, std_score = setting_obj.load_run_save_evaluate()
    print("evaluating performance...")
    print('************ Overall Performance ************')
    print('LSTM Text Classification Accuracy: ', mean_score['accuracy'])
    print('Precision: ', mean_score['precision'])
    print('Recall: ', mean_score['recall'])
    print('F1 score: ', mean_score['f1'])
    print('************ Finish ************')
    # ------------------------------------------------------
    

    