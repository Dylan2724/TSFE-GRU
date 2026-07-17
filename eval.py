#encoding=utf-8
from sklearn.metrics import mean_squared_error,mean_absolute_error, r2_score
import numpy as np


# 计算RMSE
def calcRMSE(true,pred):
    return np.sqrt(mean_squared_error(true, pred, multioutput='raw_values'))


# 计算MAE
def calcMAE(true,pred):
    return mean_absolute_error(true, pred, multioutput='raw_values')


# 计算MAPE
def calcMAPE(true, pred, epsion = 0.0000001):
    # m = (true!=0)
    h = np.abs((true-pred)/true)
    return np.mean(h,axis=0)*100
    # return np.mean(np.abs((true-pred)/true))*100

# 计算SMAPE
def calcSMAPE(true, pred):
    delim = (np.abs(true)+np.abs(pred))/2.0
    return np.mean(np.abs((true-pred)/delim),axis=0)
    # return np.mean(np.abs((true-pred)/delim))*100

# 计算r
def calcR(true, pred):
    n = len(true)
    reg = sum((pred-np.mean(pred))**2)
    total = sum((true-np.mean(true))**2)
    res = sum((true-np.mean(true))*(pred-np.mean(pred)))
    delim = res/(np.sqrt(reg) * np.sqrt(total))
    return delim
    # return r2_score(true, pred)

def calcR2(true, pred):

    return r2_score(true, pred, multioutput='raw_values')