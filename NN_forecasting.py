"""Neural network forecasting with optional time-series decomposition."""

from pathlib import Path

import eval as metrics
import numpy as np
import pandas as pd
from NN_train import predict_iteration, save_model, train
from sklearn.preprocessing import MinMaxScaler
from src.ts_decompose import ts_decompose
from src.util import create_multi_ahead_samples, divideTrainTest, load_data


MODEL_DIR = Path("102_Model")
RESULT_DIR = Path("103_Result")


def _as_2d_array(data):
    array = np.asarray(data, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    return array


def _prepare_samples(data, lag, h_train, h_test, rnn_format):
    scaler = MinMaxScaler(feature_range=(-1, 1))
    dataset = scaler.fit_transform(_as_2d_array(data))
    train_data, test_data = divideTrainTest(dataset)

    train_x, train_y = create_multi_ahead_samples(train_data, lag, h_train, RNN=rnn_format)
    test_x, test_y = create_multi_ahead_samples(test_data, lag, h_test, RNN=rnn_format)

    train_y = np.squeeze(train_y).reshape(-1, h_train)
    test_y = np.squeeze(test_y).reshape(-1, h_test)
    return scaler, train_x, train_y, test_x, test_y


def _print_shapes(component_name, train_x, train_y, test_x, test_y):
    print(f"{component_name} train X shape:", train_x.shape)
    print(f"{component_name} train y shape:", train_y.shape)
    print(f"{component_name} test X shape:", test_x.shape)
    print(f"{component_name} test y shape:", test_y.shape)


def _forecast_component(
    data,
    component_name,
    lag,
    h_train,
    h_test,
    lr,
    epoch,
    batch_size,
    hidden_num,
    method,
    use_cuda,
    iteration,
    rnn_format,
):
    scaler, train_x, train_y, test_x, test_y = _prepare_samples(
        data=data,
        lag=lag,
        h_train=h_train,
        h_test=h_test,
        rnn_format=rnn_format,
    )
    _print_shapes(component_name, train_x, train_y, test_x, test_y)

    net = train(
        train_x,
        train_y,
        epoch=epoch,
        lr=lr,
        batchSize=batch_size,
        lag=lag,
        method=method,
        hidden_num=hidden_num,
        use_cuda=use_cuda,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_model(net, MODEL_DIR / f"trained_model_{component_name}_{iteration}.pth")

    test_pred = predict_iteration(net, test_x, h_test, use_cuda=use_cuda, RNN=rnn_format)
    print(f"{component_name} prediction shape:", test_pred.shape)

    test_pred = scaler.inverse_transform(test_pred)
    test_y = scaler.inverse_transform(test_y)

    r_value = metrics.calcR(test_y, test_pred)
    rmse = metrics.calcRMSE(test_y, test_pred)
    print(f"{component_name} R:", r_value)
    print(f"{component_name} RMSE:", rmse)

    return test_pred, test_y


def single_model_forecasting_trend(
    data,
    lag,
    h_train,
    h_test,
    lr,
    epoch,
    batch_size,
    hidden_num,
    method,
    use_cuda,
    iteration,
):
    return _forecast_component(
        data=data,
        component_name="trend",
        lag=lag,
        h_train=h_train,
        h_test=h_test,
        lr=lr,
        epoch=epoch,
        batch_size=batch_size,
        hidden_num=hidden_num,
        method=method,
        use_cuda=use_cuda,
        iteration=iteration,
        rnn_format=True,
    )


def single_model_forecasting_season(
    data,
    lag,
    h_train,
    h_test,
    lr,
    epoch,
    batch_size,
    hidden_num,
    method,
    use_cuda,
    iteration,
):
    return _forecast_component(
        data=data,
        component_name="season",
        lag=lag,
        h_train=h_train,
        h_test=h_test,
        lr=lr,
        epoch=epoch,
        batch_size=batch_size,
        hidden_num=hidden_num,
        method=method,
        use_cuda=use_cuda,
        iteration=iteration,
        rnn_format=True,
    )


def single_model_forecasting_res(
    data,
    lag,
    h_train,
    h_test,
    lr,
    epoch,
    batch_size,
    hidden_num,
    method,
    use_cuda,
    iteration,
):
    return _forecast_component(
        data=data,
        component_name="res",
        lag=lag,
        h_train=h_train,
        h_test=h_test,
        lr=lr,
        epoch=epoch,
        batch_size=batch_size,
        hidden_num=hidden_num,
        method=method,
        use_cuda=use_cuda,
        iteration=iteration,
        rnn_format=False,
    )


def _write_iteration_results(iteration, test_y, test_pred, trend_y, trend_pred, season_y, season_pred, res_y, res_pred):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(test_pred).to_csv(RESULT_DIR / f"testPred_{iteration}.csv", index=False)
    pd.DataFrame(test_y).to_csv(RESULT_DIR / "testY.csv", index=False)

    r_value = metrics.calcR(test_y, test_pred)
    r_trend = metrics.calcR(trend_y, trend_pred)
    r_season = metrics.calcR(season_y, season_pred)
    r_res = metrics.calcR(res_y, res_pred)
    rmse = metrics.calcRMSE(test_y, test_pred)

    print("test R", r_value)
    print("test R_t", r_trend)
    print("test R_s", r_season)
    print("test R_r", r_res)
    print("test RMSE", rmse)

    with (RESULT_DIR / "output.txt").open("a", encoding="utf-8") as output:
        output.write(f"test {iteration}:\n")
        output.write(f"test R: {r_value}\n")
        output.write(f"test R_t: {r_trend}\n")
        output.write(f"test R_s: {r_season}\n")
        output.write(f"test R_r: {r_res}\n")
        output.write(f"test RMSE: {rmse}\n")

    return np.concatenate([r_value, rmse]).reshape(2, test_pred.shape[1])


def decomposition_model_forecasting(
    ts,
    dataset,
    lag,
    h_train,
    h_test,
    freq,
    epoch,
    lr,
    batch_size,
    hidden_num,
    use_cuda,
    method,
    iterations=3,
    residual_method="TSFE",
):
    trend, seasonal, residual = ts_decompose(ts, freq)
    errors = []

    for iteration in range(iterations):
        trend_pred, trend_y = single_model_forecasting_trend(
            trend,
            lag=lag,
            h_train=h_train,
            h_test=h_test,
            epoch=epoch,
            lr=lr,
            hidden_num=hidden_num,
            batch_size=batch_size,
            method=method,
            use_cuda=use_cuda,
            iteration=iteration,
        )

        res_pred, res_y = single_model_forecasting_res(
            residual,
            lag=lag,
            h_train=h_train,
            h_test=h_test,
            epoch=epoch,
            lr=lr,
            hidden_num=hidden_num,
            batch_size=batch_size,
            method=residual_method,
            use_cuda=use_cuda,
            iteration=iteration,
        )

        season_pred, season_y = single_model_forecasting_season(
            seasonal,
            lag=lag,
            h_train=h_train,
            h_test=h_test,
            epoch=epoch,
            lr=lr,
            hidden_num=hidden_num,
            batch_size=batch_size,
            method=method,
            use_cuda=use_cuda,
            iteration=iteration,
        )

        trend_pred = trend_pred.reshape(-1, h_test)
        trend_y = trend_y.reshape(-1, h_test)
        res_pred = res_pred.reshape(-1, h_test)
        res_y = res_y.reshape(-1, h_test)
        season_pred = season_pred.reshape(-1, h_test)
        season_y = season_y.reshape(-1, h_test)

        print("trend_pred shape is", trend_pred.shape)
        print("res_pred shape is", res_pred.shape)
        print("season_pred shape is", season_pred.shape)
        print("trend_y shape is", trend_y.shape)
        print("res_y shape is", res_y.shape)
        print("season_y shape is", season_y.shape)

        test_pred = trend_pred + res_pred + season_pred
        test_y = trend_y + res_y + season_y

        errors.append(
            _write_iteration_results(
                iteration=iteration,
                test_y=test_y,
                test_pred=test_pred,
                trend_y=trend_y,
                trend_pred=trend_pred,
                season_y=season_y,
                season_pred=season_pred,
                res_y=res_y,
                res_pred=res_pred,
            )
        )

    return errors


def main():
    lag = 60
    h_train = 1
    h_test = 12
    batch_size = 32
    epoch = 100
    method = "GRU"
    freq = 6
    lr = 0.001
    hidden_num = 10

    print("lag:", lag)
    print("batch size", batch_size)
    print("h train:", h_train)
    print("h test:", h_test)
    print("epoch:", epoch)
    print("METHOD:", method)
    print("freq:", freq)
    print("lr:", lr)

    ts, data = load_data("101_Data/monthly_PDO.csv", columnName="Value")
    decomposition_model_forecasting(
        ts=ts,
        dataset=data,
        lag=lag,
        h_train=h_train,
        h_test=h_test,
        epoch=epoch,
        lr=lr,
        use_cuda=True,
        batch_size=batch_size,
        freq=freq,
        method=method,
        hidden_num=hidden_num,
    )


if __name__ == "__main__":
    main()
