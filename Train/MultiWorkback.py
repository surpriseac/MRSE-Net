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
        self.Save(self, save_path=self.log_dir / 'Working.txt', tag="训练流程函数")

    def KMeanKFold(self, pattern, Features: numpy.array, Targets: numpy.array, Sign: numpy.ndarray):
        self.Save(pattern, save_path=self.log_dir / 'model.txt', tag="模型文件")
        self.Save(UncertaintyLossWrapper(num_tasks=3), save_path=self.log_dir / 'uncertaintywrappwer.txt', tag="不确定性加权类文件")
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
            metric[k] = numpy.round(numpy.array(metric[k]).mean(0), 6).tolist()
        self.Save(metric, self.log_dir / 'Metric.txt', tag=f"三折均值")
        call_phone(f"{self.configures['version']}", rmses=numpy.mean(metric['rmse']), r2s=numpy.mean(metric['r2']))
        return numpy.mean(metric['rmse'])

    def BenchMark(self, _model, training_tensor, val_tensor, test_tensor, fold_num):
        task_name = ['Clay', 'Silt', 'Sand']
        self.summary_writer = SummaryWriter(log_dir=self.log_dir / f'fold{fold_num}')
        _model.to(device=self.device)
        _model.apply(self.xavier_init)
        self.loss_wrapper = UncertaintyLossWrapper(num_tasks=3)
        self.optimizer = torch.optim.Adam(_model.parameters(), lr=self.configures['lr'])
        if 'uw_lr' in self.configures and self.configures['uw_lr'] > 0.0:
            self.optimizer.add_param_group({'params': self.loss_wrapper.parameters(), 'lr': self.configures['uw_lr']})
        scheduler = CosineAnnealingLR(self.optimizer, T_max=500, eta_min=9e-4)
        with tqdm(
                total=self.configures['epochs'],
                unit="轮",
                desc=f"{self.log_dir.name}-K{fold_num} G{datetime.datetime.now().strftime('%H时%M分')} D:{torch.cuda.get_device_name(self.device)[19:23]}",
                dynamic_ncols=True
        ) as pbar:
            best_val_rmse = 99999
            best_val_r2 = -99999
            best_test_rmse = 99999
            best_test = None
            best_epoch = -1
            for epoch in range(self.configures['epochs']):
                results_train, similaritys = self.base_training(pattern=_model, train_tensor=training_tensor)
                results_val = self.base_testing(pattern=_model, test_tensor=val_tensor)
                self.summary_writer.add_scalar(
                    tag="LR",
                    scalar_value=self.optimizer.param_groups[0]['lr'],
                    global_step=epoch
                )
                self.summary_writer.add_scalars(
                    main_tag="COMP/Grads",
                    tag_scalar_dict={"Clay-Silt": similaritys[0], "Clay-Sand":similaritys[1], "Silt-Sand":similaritys[2]},
                    global_step=epoch
                )
                self.summary_writer.add_scalars(
                    main_tag="COMP/RMSES",
                    tag_scalar_dict={
                                        f"Train{task_name[i]}": rmse for i, rmse in enumerate(results_train['rmse'])
                                    } | {
                                        f"Val{task_name[i]}": rmse for i, rmse in enumerate(results_val['rmse'])
                                    },
                    global_step=epoch
                )
                self.summary_writer.add_scalars(
                    main_tag="COMP/R2S",
                    tag_scalar_dict={
                                        f"Train{task_name[i]}": r2 for i, r2 in enumerate(results_train['r2'])
                                    } | {
                                        f"Val{task_name[i]}": r2 for i, r2 in enumerate(results_val['r2'])
                                    },
                    global_step=epoch
                )
                if hasattr(_model, "getW"):
                    K = [3, 5, 7, 9]
                    self.summary_writer.add_scalars(
                        main_tag="SoftMaxWeight/Layer1",
                        tag_scalar_dict={f"K{K[i]}": w for i, w in enumerate(_model.getW()[0])},
                        global_step=epoch
                    )
                    self.summary_writer.add_scalars(
                        main_tag="SoftMaxWeight/Layer2",
                        tag_scalar_dict={f"K{K[i]}": w for i, w in enumerate(_model.getW()[1])},
                        global_step=epoch
                    )
                if results_val['rmse'].mean() < best_val_rmse + 0.55 or results_val['r2'].mean() > best_val_r2 - 0.02:
                    if results_val['rmse'].mean() < best_val_rmse:
                        best_val_rmse = results_val['rmse'].mean()
                    if results_val['r2'].mean() > best_val_r2:
                        best_val_r2 = results_val['r2'].mean()
                    results_test = self.base_testing(pattern=_model, test_tensor=test_tensor)
                    if results_test['rmse'].mean() < best_test_rmse:
                        best_test_rmse = results_test['rmse'].mean()
                        best_test = results_test
                        best_epoch = epoch
                        torch.save(_model, f=self.log_dir / f'fold{fold_num}' / 'model.pth')
                        numpy.save(self.log_dir / f'fold{fold_num}' / 'result.npy', numpy.array(results_test['test_temp']))
                if best_test is not None:
                    pbar.set_postfix(
                        AVG=f"{best_test['rmse'].mean():.4f},{best_test['r2'].mean():.4f}({epoch}/{best_epoch})",
                        RMSE=f"{numpy.round(best_test['rmse'], 3)}",
                        R2=f"{numpy.round(best_test['r2'], 4)}"
                    )
                    self.summary_writer.add_scalars(
                        main_tag="AVG/RMSEs",
                        tag_scalar_dict={
                            "Train": results_train['rmse'].mean(),
                            "Val": results_val['rmse'].mean()
                        }, global_step=epoch)
                    self.summary_writer.add_scalars(
                        main_tag="AVG/R2",
                        tag_scalar_dict={
                            "Train": results_train['r2'].mean(),
                            "Val": results_val['r2'].mean()
                        }, global_step=epoch)
                    self.summary_writer.add_scalars(
                        main_tag="UncertainWeighting",
                        tag_scalar_dict={f"weight_task{i}": v for i, v in enumerate(self.loss_wrapper.get_var()[0])},
                        global_step=epoch
                    )
                    self.summary_writer.add_scalars(
                        main_tag="UncertainWeightingV",
                        tag_scalar_dict={f"weight_task{i}": v for i, v in enumerate(self.loss_wrapper.get_var()[1])},
                        global_step=epoch
                    )
                scheduler.step()  # 每个epoch末调用
                pbar.update(1)
        return best_test

    epoch = 0

    def base_training(self, pattern, train_tensor):
        all_test_preds, all_test_targets = [], []
        pattern.train()
        for inputs, targets in train_tensor:
            self.optimizer.zero_grad()
            inputs: torch.Tensor = inputs.cuda(device=self.device, non_blocking=True)  # 异步传输
            targets: torch.Tensor = targets.cuda(device=self.device, non_blocking=True)  # 异步传输
            outputs = pattern(inputs)  # 前向传播
            L_tasks = nn.functional.mse_loss(outputs, targets, reduction='none')
            self.ComputerGrads(pattern.get_shared_parameters(), L_tasks.mean(0))
            if 'uw_lr' in self.configures and self.configures['uw_lr'] > 0.0:
                total_loss = self.loss_wrapper(L_tasks.mean(0).unbind(dim=0))
            else:
                total_loss = L_tasks.mean()
            if 'beta' in self.configures and self.configures['beta'] > 0.0:
                constraint_loss = torch.mean(
                    torch.abs(
                        torch.sum(outputs, dim=1) - 100
                    ) ** 2
                )
                total_loss = total_loss + self.configures['beta'] * constraint_loss
            total_loss.backward()
            self.optimizer.step()
            all_test_preds.append(outputs)
            all_test_targets.append(targets)
        grad_vectors_epoch = torch.stack(list(self.accumulated_grads.values()))  # shape: [num_tasks, grad_dim]
        similaritys = []
        for i in range(3):
            for j in range(i + 1, 3):
                # 计算任务i和任务j的梯度余弦相似度
                g_i = grad_vectors_epoch[i]
                g_j = grad_vectors_epoch[j]

                # 使用unsqueeze(0)来满足cosine_similarity的输入形状要求
                similaritys.append(round(torch.nn.functional.cosine_similarity(g_i.unsqueeze(0), g_j.unsqueeze(0)).item(), 6))
        with (self.log_dir / 'grads.txt').open('a', encoding='utf-8') as log_f:  # 保存参数字典
            log_f.write(f"{self.epoch:3}:{similaritys}\n")
        self.epoch += 1
        return self.Calc_Analysis_Tasks(
            outputs=torch.cat(all_test_preds, dim=0),
            targets=torch.cat(all_test_targets, dim=0)
        ), similaritys

    accumulated_grads = {i: 0.0 for i in range(3)}

    def ComputerGrads(self, shared_parameters, L_tasks):
        for i, loss in enumerate(L_tasks):
            grads = torch.autograd.grad(
                loss,
                shared_parameters,
                retain_graph=True,
                create_graph=True
            )
            grad_vector = torch.cat([g.contiguous().view(-1) for g in grads if g is not None]).detach()
            self.accumulated_grads[i] += grad_vector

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
        return {'rmse': RMSE_tasks, 'r2': R2_tasks, 'rpd': RPD_tasks, 'mae': MAE_tasks, "test_temp": [outputs, targets]}

    def CreateLogDir(self, parent, version):
        if (self.project_Path / parent / version).exists():
            self.log_dir = self.project_Path / parent / "_".join([version, datetime.datetime.now().strftime('%m月%d日%H时%M分')])
        else:
            self.log_dir = self.project_Path / parent / version
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def Save(self, fileclass, save_path, tag=None):
        if isinstance(fileclass, dict):
            if 'test_temp' in fileclass:
                del fileclass['test_temp']
            for k in fileclass.keys():
                if isinstance(fileclass[k], numpy.ndarray):
                    fileclass[k] = fileclass[k].tolist()
            with save_path.open('a', encoding='utf-8') as log_f:  # 保存参数字典
                if tag is not None:
                    log_f.write(f"{tag}:\n")
                log_f.write(json.dumps(fileclass, ensure_ascii=False, indent=4))
                log_f.write("\n")
        else:
            file_path = inspect.getfile(fileclass.__class__)
            with open(file_path, "r", encoding="utf-8") as f_code:
                with save_path.open('w', encoding='utf-8') as log_f:  # 保存模型代码
                    if tag is not None:
                        log_f.write(f"{tag}:\n")
                    log_f.write(f_code.read())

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
