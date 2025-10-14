import copy
import inspect
import json
import random
import datetime
from pathlib import Path
from collections.abc import Iterable
import numpy
import requests
import torch
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split, StratifiedKFold
from torch import nn
from torch.nn import init
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from Block.UNcertainyWeighting import UncertaintyLossWrapper


class Working:
    torch.autograd.set_detect_anomaly(True)
    project_Path = Path(__file__).resolve().parent.parent
    device = torch.device(f"cuda:1")
    summary_writer = None
    optimizer = None
    loss_wrapper = None
    fold_logger = None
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
        metric = {'rmse': [], 'r2': [], 'rpd': [], 'mae': []}
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed_spilt)
        for fold, (trainval_index, test_index) in enumerate(skf.split(Targets, Sign)):
            X_train, X_val, y_train, y_val = train_test_split(
                Features[trainval_index], Targets[trainval_index], shuffle=True,
                test_size=0.2, stratify=Sign[trainval_index], random_state=self.seed_spilt
            )
            results_test = self.BenchMark(
                copy.deepcopy(pattern),
                training_tensor=self.Tensorization(X_train, y_train, self.configures['batch_size']),
                val_tensor=self.Tensorization(X_val, y_val),
                test_tensor=self.Tensorization(Features[test_index], Targets[test_index]),
                fold_num=fold + 1
            )
            for k in metric:
                metric[k].append(results_test[k])
            self.Save(results_test, self.log_dir / 'Metric.txt', tag=f"Fold-{fold + 1}")
        for k in metric:
            metric[k] = numpy.round(numpy.array(metric[k]).mean(0), 6)
        self.Save(metric, self.log_dir / 'Metric.txt', tag=f"三折均值")
        return numpy.mean(metric['rmse'])

    def Save(self, fileclass, save_path, tag=None):
        avg = [0.0, 0.0, 0.0, 0.0]
        for i, k in enumerate(fileclass.keys()):
            if isinstance(fileclass[k], numpy.ndarray):
                avg[i] = float(numpy.mean(fileclass[k]))
                fileclass[k] = fileclass[k].tolist()
        fileclass['avg'] = avg
        with save_path.open('a', encoding='utf-8') as log_f:  # 保存参数字典
            if tag is not None:
                log_f.write(f"{tag}:\n")
            log_f.write(json.dumps(fileclass, ensure_ascii=False, indent=4))
            log_f.write("\n")

    def BenchMark(self, _model, training_tensor, val_tensor, test_tensor, fold_num):
        _model.to(device=self.device)
        _model.apply(self.kaiming_init)
        self.loss_wrapper = UncertaintyLossWrapper(num_tasks=3)
        self.optimizer = torch.optim.Adam(_model.parameters(), lr=self.configures['lr'])
        if 'uw_lr' in self.configures and self.configures['uw_lr'] > 0.0:
            self.optimizer.add_param_group({'params': self.loss_wrapper.parameters(), 'lr': self.configures['uw_lr']})
        scheduler = CosineAnnealingLR(self.optimizer, T_max=500, eta_min=5e-4)
        with tqdm(
                total=self.configures['epochs'],
                unit="轮",
                desc=f"{self.log_dir.name}-K{fold_num} G{datetime.datetime.now().strftime('%H时%M分')} D:{torch.cuda.get_device_name(self.device)[19:23]}",
                dynamic_ncols=True
        ) as pbar:
            best_val_rmse = 99999
            best_test = None
            best_epoch = -1
            for epoch in range(self.configures['epochs']):
                self.base_training(pattern=_model, train_tensor=training_tensor)
                results_val = self.base_testing(pattern=_model, test_tensor=val_tensor)
                if results_val['rmse'].mean() < best_val_rmse:
                    best_val_rmse = results_val['rmse'].mean()
                    best_test = self.base_testing(pattern=_model, test_tensor=test_tensor)
                    best_epoch = epoch
                if best_test is not None:
                    pbar.set_postfix(
                        AVG=f"{best_test['rmse'].mean():.4f},{best_test['r2'].mean():.4f}({epoch}/{best_epoch})",
                        RMSE=f"{numpy.round(best_test['rmse'], 3)}",
                        R2=f"{numpy.round(best_test['r2'], 4)}"
                    )
                scheduler.step()  # 每个epoch末调用
                pbar.update(1)
        return best_test

    def base_training(self, pattern, train_tensor):
        all_test_preds, all_test_targets = [], []
        pattern.train()
        for inputs, targets in train_tensor:
            self.optimizer.zero_grad()
            inputs: torch.Tensor = inputs.cuda(device=self.device, non_blocking=True)  # 异步传输
            targets: torch.Tensor = targets.cuda(device=self.device, non_blocking=True)  # 异步传输
            outputs = pattern(inputs)  # 前向传播
            L_tasks = nn.functional.mse_loss(outputs, targets, reduction='none')
            if 'uw_lr' in self.configures and self.configures['uw_lr'] > 0.0:
                total_loss = self.loss_wrapper(L_tasks.mean(0).unbind(dim=0))
            else:
                total_loss = L_tasks.mean()
            if 'beta' in self.configures and self.configures['beta'] > 0.0:
                constraint_loss = torch.mean(
                    torch.abs(
                        torch.sum(outputs, dim=1) - 100
                    )
                )
                total_loss = total_loss + self.configures['beta'] * constraint_loss
            total_loss.backward()
            self.optimizer.step()
            all_test_preds.append(outputs)
            all_test_targets.append(targets)
        return self.Calc_Analysis_Tasks(
            outputs=torch.cat(all_test_preds, dim=0),
            targets=torch.cat(all_test_targets, dim=0)
        )

    def base_testing(self, pattern, test_tensor):
        all_test_preds, all_test_targets = [], []
        pattern.eval()
        with torch.no_grad():
            for inputs, targets in test_tensor:
                inputs: torch.Tensor = inputs.cuda(device=self.device, non_blocking=True)  # 异步传输
                targets: torch.Tensor = targets.cuda(device=self.device, non_blocking=True)  # 异步传输
                outputs = pattern(inputs)  # 前向传播
                all_test_preds.append(outputs)
                all_test_targets.append(targets)
        return self.Calc_Analysis_Tasks(
            outputs=torch.cat(all_test_preds, dim=0),
            targets=torch.cat(all_test_targets, dim=0)
        )

    @staticmethod
    def Calc_Analysis_Tasks(outputs: torch.Tensor, targets: torch.Tensor):  # outputs/targets  [B,num_tasks]
        outputs = outputs.cpu().detach().numpy()
        targets = targets.cpu().detach().numpy()
        std_targets = numpy.std(targets, axis=0, ddof=1)  # 样本标准差
        RMSE_tasks = numpy.sqrt(numpy.mean((outputs - targets) ** 2, axis=0))
        R2_tasks = r2_score(targets, outputs, multioutput='raw_values')
        MAE_tasks = mean_absolute_error(outputs, targets, multioutput='raw_values')
        RPD_tasks = std_targets / RMSE_tasks
        return {'rmse': RMSE_tasks, 'r2': R2_tasks, 'rpd': RPD_tasks, 'mae': MAE_tasks}

    def CreateLogDir(self, parent, version):
        if (self.project_Path / parent / version).exists():
            self.log_dir = self.project_Path / parent / "_".join([version, datetime.datetime.now().strftime('%m月%d日%H时%M分')])
        else:
            self.log_dir = self.project_Path / parent / version
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def kaiming_init(m):
        if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                init.zeros_(m.bias)

    @staticmethod
    def xavier_init(m):
        if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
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
                HS_DataSet(features, targets), batch_size=batch_size, num_workers=16, pin_memory=True, shuffle=True,
                drop_last=False, prefetch_factor=40, persistent_workers=True, worker_init_fn=worker_init_fn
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


def call_phone(name, rmses, r2s, url="https://api.day.app/dGMrpyTtxnKBU3KKUo7LNM/"):
    try:
        requests.get(
            url + f"输出/P{name}\n"
                  f"avg_rmse={rmses:.6f}\n"
                  f"avg_r2={r2s:.6f}\n"
                  f"time={datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            proxies={}
        )
    except requests.exceptions.RequestException as e:
        pass
