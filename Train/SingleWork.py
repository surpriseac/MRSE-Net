import copy
import datetime
import inspect
import json
import random
from pathlib import Path

import numpy
import torch
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn, optim
from torch.nn import init
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


class Working:
    torch.autograd.set_detect_anomaly(True)
    project_Path = Path(__file__).resolve().parent.parent
    device = None
    summary_writer = None
    optimizer = None
    criterion = None
    log_dir = None
    seed_spilt = 22

    def Seed(self, seed=22):  # 设置全局随机种子
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        numpy.random.seed(seed)
        self.seed_spilt = seed

    def __init__(self, configures):
        self.configures = configures
        self.device = torch.device(f"cuda:{self.configures['id']}")
        self.Seed(configures['seed'])
        self.CreateLogDir(self.configures['parent'], self.configures['version'])
        self.Save(self.configures, save_path=self.log_dir / 'Configures.txt', tag="超参数")

    def KMeanKFold(self, pattern, Features: numpy.array, Targets: numpy.array, Sign: numpy.ndarray):
        results = {'rmse': 0, 'r2': 0, 'mae': 0, 'rpd': 0}
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed_spilt)
        run_fold_num = 0
        for fold, (trainval_index, test_index) in enumerate(skf.split(Targets, Sign)):
            X_train, X_val, y_train, y_val = train_test_split(
                Features[trainval_index], Targets[trainval_index],
                test_size=0.2, stratify=Sign[trainval_index], random_state=self.seed_spilt
            )
            training_tensor = self.Tensorization(X_train, y_train, self.configures['batch_size'])
            val_tensor = self.Tensorization(X_val, y_val)
            test_tensor = self.Tensorization(Features[test_index], Targets[test_index])
            best_test = self.BenchMark(
                copy.deepcopy(pattern),
                training_tensor=training_tensor,
                val_tensor=val_tensor,
                test_tensor=test_tensor,
                fold_num=fold
            )
            run_fold_num += 1
            for key in results.keys():
                results[key] += best_test[key]
            self.Save(best_test, self.log_dir / 'Metric.txt', tag=f"Fold-{fold + 1}")
        for k in results.keys():
            results[k] = results[k] / run_fold_num
        self.Save(results, self.log_dir / 'Metric.txt', tag=f"三折均值")
        print(f"K折均值：{results}")

    def BenchMark(self, _model, training_tensor, val_tensor, test_tensor, fold_num):
        best_val = {'rmse': 10000}
        best_test = {'rmse': 10000}
        _model.to(device=self.device)
        _model.apply(self.kaiming_init)  # relu
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(_model.parameters(), lr=self.configures['lr'])
        scheduler = CosineAnnealingLR(self.optimizer, T_max=500, eta_min=5e-4)
        with tqdm(
                total=self.configures['epochs'],
                unit="轮",
                desc=f"{self.log_dir.name}-K{fold_num} G{datetime.datetime.now().strftime('%H时%M分')} D:{torch.cuda.get_device_name(self.device)[19:23]}",
                dynamic_ncols=True
        ) as pbar:
            for epoch in range(self.configures['epochs']):
                if hasattr(_model, "set_tau"):
                    _model.set_tau(epoch)
                self.Model_Traing(pattern=_model, train_tensor=training_tensor)
                val_rdict = self.Model_Validation(pattern=_model, test_tensor=val_tensor)
                if val_rdict['rmse'] < best_val['rmse']:
                    best_val = val_rdict
                    test_rdict = self.Model_Validation(pattern=_model, test_tensor=test_tensor)
                    if test_rdict['rmse'] < best_test['rmse']:
                        best_test = test_rdict
                        best_epoch = epoch
                pbar.set_postfix(
                    RMSE=f"{best_test['rmse']:.4f}",
                    R2=f"{best_test['r2']:.4f}",
                    RPD=f"{best_test['rpd']:.3f}",
                    MAE=f"{best_test['mae']:.3f}",
                    BestP=f"{epoch}({best_epoch})"
                )
                scheduler.step()  # 每个epoch末调用
                pbar.update(1)
        return best_test

    def Model_Traing(self, pattern, train_tensor):
        all_preds, all_labels = [], []
        pattern.train()
        for inputs, labels in train_tensor:
            inputs = inputs.cuda(device=self.device, non_blocking=True)  # 异步传输
            labels = labels.cuda(device=self.device, non_blocking=True).view(-1)  # 异步传输
            outputs = pattern(inputs).view(-1)  # 前向传播
            loss = self.criterion(outputs, labels)
            self.optimizer.zero_grad()  # 清空梯度
            loss.backward()  # 反向传播
            self.optimizer.step()
            all_preds.append(outputs)
            all_labels.append(labels)

    def Model_Validation(self, pattern, test_tensor):
        all_preds, all_labels = [], []
        pattern.eval()
        with torch.no_grad():
            for inputs, labels in test_tensor:
                inputs = inputs.cuda(device=self.device, non_blocking=True)  # 异步传输
                labels = labels.cuda(device=self.device, non_blocking=True).view(-1)  # 异步传输
                outputs = pattern(inputs).view(-1)  # 前向传播
                all_preds.append(outputs)
                all_labels.append(labels)
        return self.evaluate(all_labels, all_preds)

    @staticmethod
    def evaluate(true_array, pred_array):
        true_array = torch.cat(true_array, dim=0).cpu().detach().numpy()
        pred_array = torch.cat(pred_array, dim=0).cpu().detach().numpy()
        mse = mean_squared_error(true_array, pred_array)
        rmse = numpy.sqrt(mse)
        r2 = r2_score(true_array, pred_array)
        mae = mean_absolute_error(true_array, pred_array)
        rpd = numpy.std(true_array) / rmse
        return {'rmse': rmse, 'r2': r2, 'mae': mae, 'rpd': rpd}

    def CreateLogDir(self, parent, version):
        if (self.project_Path / parent / version).exists():
            self.log_dir = self.project_Path / parent / "_".join([version, datetime.datetime.now().strftime('%m月%d日%H时%M分')])
        else:
            self.log_dir = self.project_Path / parent / version
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def Save(self, fileclass, save_path, tag=None):
        for k in fileclass.keys():
            if isinstance(fileclass[k], numpy.ndarray):
                fileclass[k] = fileclass[k].tolist()
        with save_path.open('a', encoding='utf-8') as log_f:  # 保存参数字典
            if tag is not None:
                log_f.write(f"{tag}:\n")
            log_f.write(json.dumps(fileclass, ensure_ascii=False, indent=4))
            log_f.write("\n")

    @staticmethod
    def kaiming_init(m):
        if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                init.zeros_(m.bias)

    @staticmethod
    def Tensorization(features, targets, batch_size=-1):
        features = features[:, numpy.newaxis, :]
        if batch_size == -1:
            tensor = DataLoader(
                HS_DataSet(features, targets), batch_size=len(targets), pin_memory=True, drop_last=False
            )
        else:
            tensor = DataLoader(
                HS_DataSet(features, targets), batch_size=batch_size, num_workers=24, pin_memory=True, shuffle=True,
                drop_last=False, prefetch_factor=20, persistent_workers=True, worker_init_fn=worker_init_fn
            )
        return tensor


def worker_init_fn(worker_id):
    numpy.random.seed(32 + worker_id)
    random.seed(32 + worker_id)


class HS_DataSet(Dataset):
    def __init__(self, features, targets):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]
