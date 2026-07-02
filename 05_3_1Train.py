import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    silhouette_score, davies_bouldin_score
)
import time
from datetime import timedelta
from scipy.stats import scoreatpercentile
import numpy as np
import warnings

# 导入自定义模块
from model.Plot import plot_training_curves, plot_confusion_matrix, plot_tsne, plot_auroc, calculate_model_stats
from model.model_ZDD6_增加局部个体对比损失 import SignalFusionNN
from loss6能量正则化 import EnergyLoss, FamilyEmbeddingContrastiveLoss, ClassContrastiveLoss
# 导入数据集
from dataset.STFTTrainDataset import STFTTrainDataset
from dataset.ZDDTrainDataset import ZDDTrainDataset
from dataset.STFTTestDataset13 import STFTTestDataset13
from dataset.ZDDTestDataset13 import ZDDTestDataset13
from dataset.STFTTestDataset import STFTTestDataset
from dataset.ZDDTestDataset19 import ZDDTestDataset19

os.makedirs('./modelpth', exist_ok=True)
os.makedirs('./plot', exist_ok=True)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------- 训练相关常量与类 ----------------------------
TRAIN_LABEL_TO_FAMILY = {0:0,1:0,2:1,3:2,4:2,5:3,6:3,7:4,8:4,9:5,10:5,11:6,12:6}
NUM_KNOWN_FAMILIES = 7

# 训练用组合数据集
class CombinedDatasetTrain(Dataset):
    def __init__(self, stft_dataset, STESER_dataset, label_to_family_map):
        assert len(stft_dataset) == len(STESER_dataset)
        self.stft_dataset = stft_dataset
        self.STESER_dataset = STESER_dataset
        self.label_to_family_map = label_to_family_map

    def __len__(self):
        return len(self.stft_dataset)

    def __getitem__(self, idx):
        stft_data, label, stft_info = self.stft_dataset[idx]
        STESER_data, label_steser, STESER_info = self.STESER_dataset[idx]
        assert label == label_steser, f"标签不一致: {label} vs {label_steser}"
        family_label = self.label_to_family_map[label]
        return stft_data, STESER_data, label, family_label, (stft_info, STESER_info)

# 训练器类
class Trainer:
    def __init__(self, model, train_loader, val_loader,
                 criterion_ce, criterion_manifold,
                 criterion_family, criterion_class, criterion_energy,
                 lambda_manifold, lambda_family, lambda_class, lambda_energy,
                 optimizer, device, scheduler=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion_ce = criterion_ce
        self.criterion_manifold = criterion_manifold
        self.criterion_family = criterion_family
        self.criterion_class = criterion_class
        self.criterion_energy = criterion_energy
        self.lambda_manifold = lambda_manifold
        self.lambda_family = lambda_family
        self.lambda_class = lambda_class
        self.lambda_energy = lambda_energy
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler

        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.epoch_times = []

    def train_epoch(self):
        self.model.train()
        running_loss = running_loss_ce = running_loss_man = running_loss_fam = running_loss_cls = running_loss_energy = 0.0

        for batch_idx, (stft_data, STESER_data, target, family_target, _) in enumerate(self.train_loader):
            stft_data = stft_data.to(self.device)
            STESER_data = STESER_data.to(self.device)
            target = target.to(self.device)
            family_target = family_target.to(self.device)

            self.optimizer.zero_grad()

            # 前向传播
            logits, probs, time_feat, freq_feat, h_joint = self.model(stft_data, STESER_data)

            # 1. 分类损失 + 流形损失
            loss_ce = self.criterion_ce(logits, target)
            loss_manifold = self.criterion_manifold(time_feat, freq_feat)  # 时频一致性

            # 2. 对比损失
            loss_family = self.criterion_family(h_joint, family_target)
            loss_class = self.criterion_class(h_joint, target)

            # 3. 生成伪未知样本（特征空间负Mixup）
            with torch.no_grad():
                lam = torch.rand(logits.size(0), 1, device=self.device) * 0.5 - 1.0  # λ ∈ [-1.0, -0.5]
                idx = torch.randperm(logits.size(0), device=self.device)
                logits_pseudo = lam * logits + (1 - lam) * logits[idx]
            # 能量损失
            loss_energy, energy_info = self.criterion_energy(logits, logits_pseudo)

            # 总损失
            loss = (loss_ce +
                    self.lambda_manifold * loss_manifold +
                    self.lambda_family * loss_family +
                    self.lambda_class * loss_class +
                    self.lambda_energy * loss_energy)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.optimizer.step()

            # 记录
            bs = target.size(0)
            running_loss += loss.item() * bs
            running_loss_ce += loss_ce.item() * bs
            running_loss_man += loss_manifold.item() * bs
            running_loss_fam += loss_family.item() * bs
            running_loss_cls += loss_class.item() * bs
            running_loss_energy += loss_energy.item() * bs

            if batch_idx % 50 == 0:
                print(f"   [Batch {batch_idx:3d}] "
                      f"Energy: ↓{energy_info['energy_known_mean']:+6.2f} ↑{energy_info['energy_unknown_mean']:+6.2f} | "
                      f"Total: {loss.item():.4f}")

        n = len(self.train_loader.dataset)
        avg_loss = running_loss / n
        print(f"  → 训练损失: {avg_loss:.4f} | CE:{running_loss_ce/n:.3f} "
              f"Man:{running_loss_man/n:.3f} Fam:{running_loss_fam/n:.3f} "
              f"Cls:{running_loss_cls/n:.3f} Energy:{running_loss_energy/n:.3f}")
        return avg_loss

    def validate(self):
        self.model.eval()
        val_loss = 0.0
        preds, trues = [], []
        with torch.no_grad():
            for stft_data, STESER_data, target, _, _ in self.val_loader:
                stft_data = stft_data.to(self.device)
                STESER_data = STESER_data.to(self.device)
                target = target.to(self.device)
                logits, _, _, _, _ = self.model(stft_data, STESER_data)
                loss = self.criterion_ce(logits, target)
                val_loss += loss.item()
                pred = logits.argmax(dim=1)
                preds.extend(pred.cpu().numpy())
                trues.extend(target.cpu().numpy())
        acc = accuracy_score(trues, preds)
        return val_loss / len(self.val_loader), acc

    def train(self, num_epochs, save_path, start_epoch=0, best_val_acc=0.0):
        print(f"开始训练（已启用 Energy-Based Unknown Suppression）...")
        for epoch in range(start_epoch, num_epochs):
            start_time = time.time()
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            train_loss = self.train_epoch()
            val_loss, val_acc = self.validate()

            if self.scheduler:
                self.scheduler.step(val_loss)

            epoch_time = time.time() - start_time
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:5.2f}% | Time: {timedelta(seconds=int(epoch_time))}")

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            self.epoch_times.append(epoch_time)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'best_val_acc': best_val_acc,
                }, save_path)
                print(f"  *** 保存最佳模型 → {save_path} ***")

        plot_training_curves(self.train_losses, self.val_losses, self.val_accuracies, self.epoch_times)
        print(f"\n训练完成！最佳验证准确率: {best_val_acc*100:.2f}%")
        return best_val_acc

# ---------------------------- 开集分类相关常量与函数 ----------------------------
NUM_KNOWN_CLASSES = 13  # 已知类：A1,A2,B,C1,C2,D1,D2,E1,E2,F1,F2,G1,G2

# 已知类标签 -> 对应的新颖类标签
KNOWN_CLASS_TO_NOVEL_LABEL = {
    0: 13,  # A1 -> A3(N)
    1: 13,  # A2 -> A3(N)
    2: -1,  # B类无对应新颖类
    3: 14,  # C1 -> C3(N)
    4: 14,  # C2 -> C3(N)
    5: 15,  # D1 -> D3(N)
    6: 15,  # D2 -> D3(N)
    7: 16,  # E1 -> E3(N)
    8: 16,  # E2 -> E3(N)
    9: 17,  # F1 -> F3(N)
    10: 17,  # F2 -> F3(N)
    11: 18,  # G1 -> G3(N)
    12: 18  # G2 -> G3(N)
}

# B 族对应的已知类标签
CLASS_B_LABEL = 2

# 评估用组合数据集
class CombinedDatasetEval(Dataset):
    def __init__(self, stft_dataset, STESER_dataset):
        assert len(stft_dataset) == len(STESER_dataset), "STFT数据集和相关性数据集长度必须一致"
        self.stft_dataset = stft_dataset
        self.STESER_dataset = STESER_dataset

    def __len__(self):
        return len(self.stft_dataset)

    def __getitem__(self, idx):
        stft_data, label, stft_info = self.stft_dataset[idx]
        STESER_data, label_steser, STESER_info = self.STESER_dataset[idx]
        assert label == label_steser, f"样本{idx}的标签在两个数据集不一致"
        return stft_data, STESER_data, label, (stft_info, STESER_info)

# COSR 核心函数
@torch.no_grad()
def compute_class_thresholds(model, train_loader, device, softmax_percentile, distance_percentile):
    """计算13个已知类各自的类别原型、Softmax阈值和距离阈值"""
    print(
        f"计算 {NUM_KNOWN_CLASSES} 个已知类别的原型、Softmax 阈值 ({softmax_percentile}th) 和 L2 距离阈值 ({distance_percentile}th)...")
    model.eval()
    all_h_joint = []
    all_known_labels = []
    all_probs_13 = []

    for stft_data, STESER_data, known_label, _ in train_loader:
        stft_data = stft_data.to(device)
        STESER_data = STESER_data.to(device)

        logits_13, probs_13, _, _, h_joint = model(stft_data, STESER_data)

        all_h_joint.append(h_joint.cpu())
        all_known_labels.append(known_label.cpu())
        all_probs_13.append(probs_13.cpu())

    all_h_joint = torch.cat(all_h_joint, dim=0)
    all_known_labels = torch.cat(all_known_labels, dim=0)
    all_probs_13 = torch.cat(all_probs_13, dim=0)

    feature_dim = all_h_joint.shape[1]
    class_prototypes = torch.zeros((NUM_KNOWN_CLASSES, feature_dim), device=device)
    softmax_thresholds = np.zeros(NUM_KNOWN_CLASSES)
    distance_thresholds = np.zeros(NUM_KNOWN_CLASSES)

    for i in range(NUM_KNOWN_CLASSES):
        class_mask = (all_known_labels == i)
        if class_mask.sum() > 0:
            class_features = all_h_joint[class_mask].to(device)
            class_probs = all_probs_13[class_mask].to(device)

            # 1. 计算类别原型（类中心）
            prototype = class_features.mean(dim=0)
            class_prototypes[i] = prototype

            # 2. 计算 Softmax 阈值
            max_probs_for_class_i = torch.max(class_probs, dim=1)[0].cpu().numpy()
            softmax_thresholds[i] = scoreatpercentile(max_probs_for_class_i, softmax_percentile)

            # 3. 计算距离阈值
            distances = torch.norm(class_features - prototype, p=2, dim=1)
            distance_thresholds[i] = scoreatpercentile(distances.cpu().numpy(), distance_percentile)
        else:
            print(f"警告：训练集中未找到类别 {i} 的样本")
            softmax_thresholds[i] = 0.0
            distance_thresholds[i] = np.inf

    print(f"类别原型计算完毕 (共 {NUM_KNOWN_CLASSES} 个)")
    return class_prototypes, softmax_thresholds, distance_thresholds

@torch.no_grad()
def evaluate_cosr(model, data_loader, class_prototypes, softmax_thresholds,
                  distance_thresholds, device, class_names_19):
    """评估函数：未知类仅与已知类中心比较，不使用族中心"""
    model.eval()
    all_final_preds = []
    all_targets = []
    all_probs_13_class = []
    all_h_joint_features = []
    all_stft_vectors = []
    all_corr_vectors = []
    inference_times = []

    class_prototypes = class_prototypes.to(device)  # 仅使用已知类中心

    for stft_data, STESER_data, target, _ in data_loader:
        stft_data = stft_data.to(device)
        STESER_data = STESER_data.to(device)
        target_cpu = target.numpy()
        all_targets.extend(target_cpu)

        # 推理
        start_time = time.time()
        _, probs_13, stft_vector, corr_vector, h_joint = model(stft_data, STESER_data)
        end_time = time.time()
        inference_times.append((end_time - start_time) * 1000 / len(target))

        all_probs_13_class.extend(probs_13.cpu().numpy())
        all_h_joint_features.extend(h_joint.cpu().numpy())
        all_stft_vectors.extend(stft_vector.cpu().numpy())
        all_corr_vectors.extend(corr_vector.cpu().numpy())

        batch_preds = []
        for i in range(len(target)):
            h_sample = h_joint[i]
            probs_sample = probs_13[i]

            # 1. 找到最大预测已知类 k
            max_prob, predicted_known_class = torch.max(probs_sample, 0)
            k = predicted_known_class.item()

            # 2. B类跳过开放集检测（直接判定为已知类）
            if k == CLASS_B_LABEL:
                is_novel = False
            else:
                # 3. 开放集筛选（Softmax OR Distance）
                tau_softmax_k = softmax_thresholds[k]
                tau_distance_k = distance_thresholds[k]
                prototype_k = class_prototypes[k]

                is_novel_by_softmax = max_prob.item() < tau_softmax_k
                dist_to_own_prototype = torch.norm(h_sample - prototype_k, p=2)
                is_novel_by_distance = dist_to_own_prototype.item() > tau_distance_k

                is_novel = is_novel_by_softmax or is_novel_by_distance

            # 4. 决策与细分
            if is_novel:
                # 计算与所有已知类中心的距离（13个已知类）
                distances_to_classes = torch.norm(class_prototypes - h_sample, p=2, dim=1)
                _, closest_class_idx = torch.min(distances_to_classes, dim=0)  # 最近的已知类索引（0-12）
                closest_class = closest_class_idx.item()

                # 根据已知类映射到对应的新颖类
                predicted_label = KNOWN_CLASS_TO_NOVEL_LABEL.get(closest_class, 13)

                # 确保B类不会被映射
                if predicted_label == -1:
                    predicted_label = 13  # fallback到A3(N)

                batch_preds.append(predicted_label)
            else:
                # 判定为已知类（0-12）
                batch_preds.append(k)

        all_final_preds.extend(batch_preds)

    # 计算19类性能
    accuracy = accuracy_score(all_targets, all_final_preds)
    class_report = classification_report(all_targets, all_final_preds, target_names=class_names_19, digits=4,
                                         zero_division=0)
    conf_matrix = confusion_matrix(all_targets, all_final_preds, labels=list(range(len(class_names_19))))
    avg_inference_time = np.mean(inference_times)

    print(f"COSR (19类) 准确率: {accuracy:.4f}")
    print(f"COSR 平均单样本推理时间: {avg_inference_time:.4f} ms")
    print(f"\nCOSR (19类) 分类报告:")
    print(class_report)

    return (accuracy, class_report, conf_matrix, all_final_preds, all_targets,
            all_probs_13_class, np.array(all_h_joint_features), np.array(all_stft_vectors),
            np.array(all_corr_vectors), avg_inference_time)

# 辅助函数
def save_training_stats(inference_time, params, flops, auroc_scores, sil_score=None, db_index=None):
    """保存训练统计信息（包含聚类指标）"""
    with open('./plot/cosr_training_stats.txt', 'w') as f:
        f.write("COSR 评估统计信息 (类别阈值筛选 + 已知类中心细分)\n")
        f.write("=" * 50 + "\n")
        f.write(f"单样本推理时间 (COSR): {inference_time:.4f} ms\n")
        f.write(f"模型总参数: {params}\n")
        f.write(f"模型FLOPs: {flops}\n")

        # 聚类评估指标
        f.write("\n【聚类评估指标 (基于融合特征 H_joint)】\n")
        if sil_score is not None:
            f.write(f"Silhouette Score (轮廓系数): {sil_score:.4f} (越接近1越好)\n")
        else:
            f.write(f"Silhouette Score (轮廓系数): 无法计算 (样本/类别数不足)\n")
        if db_index is not None:
            f.write(f"Davies Bouldin Index (戴维斯-布尔丁指数): {db_index:.4f} (越接近0越好)\n")
        else:
            f.write(f"Davies Bouldin Index (戴维斯-布尔丁指数): 无法计算 (样本/类别数不足)\n")

        f.write("\nAUROC分数 (仅限13个已知类):\n")
        if auroc_scores:
            for class_name, score in auroc_scores.items():
                f.write(f"{class_name}: {score:.4f}\n")
        else:
            f.write("AUROC 未计算 (测试集中没有已知类样本)\n")

    print("训练统计信息已保存到 ./plot/cosr_training_stats.txt")

# ---------------------------- 主程序 ----------------------------
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    best_model_path = './modelpth/signal_fusion_best_with_energy.pth'
    results_path = './modelpth/cosr_training_results.pth'

    # ---------------------------- 第一步：模型训练 ----------------------------
    print("\n===== 开始模型训练 =====")
    # 超参数
    num_epochs = 1
    batch_size = 32
    num_classes = 13
    embedding_dim = 128

    lambda_manifold = 0.1
    lambda_family = 0.5
    lambda_class = 0.3
    lambda_energy = 0.4   # 推荐 0.3~0.6

    # 数据加载（训练用）
    stft_train = STFTTrainDataset(path_txt='./train_labels.txt')
    zdd_train = ZDDTrainDataset(path_txt='./train_labels.txt')
    train_dataset = CombinedDatasetTrain(stft_train, zdd_train, TRAIN_LABEL_TO_FAMILY)

    stft_val = STFTTestDataset13(path_txt='./test_labels.txt')
    zdd_val = ZDDTestDataset13(path_txt='./test_labels.txt')
    val_dataset = CombinedDatasetTrain(stft_val, zdd_val, TRAIN_LABEL_TO_FAMILY)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # 模型 & 损失 & 优化器
    model = SignalFusionNN(num_classes=num_classes)

    criterion_ce = nn.CrossEntropyLoss()
    criterion_manifold = nn.MSELoss()
    criterion_family = FamilyEmbeddingContrastiveLoss(num_families=7, embedding_dim=embedding_dim, temperature=0.2).to(device)
    criterion_class = ClassContrastiveLoss(temperature=0.2).to(device)
    criterion_energy = EnergyLoss(T=10.0, margin_known=-10.0, margin_unknown=10.0).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion_ce=criterion_ce,
        criterion_manifold=criterion_manifold,
        criterion_family=criterion_family,
        criterion_class=criterion_class,
        criterion_energy=criterion_energy,
        lambda_manifold=lambda_manifold,
        lambda_family=lambda_family,
        lambda_class=lambda_class,
        lambda_energy=lambda_energy,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler
    )

    best_acc = trainer.train(
        num_epochs=num_epochs,
        save_path=best_model_path
    )

    # ---------------------------- 第二步：开集分类评估 ----------------------------
    print("\n===== 开始开集分类评估 =====")
    # 1. 加载训练好的模型
    num_classes = NUM_KNOWN_CLASSES
    model = SignalFusionNN(num_classes=num_classes).to(device)

    try:
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"加载最佳模型成功 (Epoch {checkpoint['epoch'] + 1}, 验证准确率: {checkpoint['val_acc']:.4f})")
    except FileNotFoundError:
        print(f"错误: 未找到模型文件 {best_model_path}")
        exit()
    except KeyError:
        print(f"错误: 模型文件 {best_model_path} 格式不正确")
        exit()

    # 2. 加载数据加载器（评估用）
    batch_size_eval = 128

    # a) 训练集 (计算原型和阈值)
    print("加载训练集 (13类) 用于原型和阈值计算...")
    stft_train_dataset = STFTTrainDataset(path_txt='./train_labels.txt')
    steser_train_dataset = ZDDTrainDataset(path_txt='./train_labels.txt')
    train_combined_dataset = CombinedDatasetEval(stft_train_dataset, steser_train_dataset)
    train_loader = DataLoader(
        train_combined_dataset, batch_size=batch_size_eval, shuffle=False, num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )

    # b) 测试集 (19类)
    print("加载 COSR 测试集 (19类) 用于最终评估...")
    stft_test_dataset = STFTTestDataset(path_txt='./test_labels.txt')
    steser_test_dataset = ZDDTestDataset19(path_txt='./test_labels.txt')
    test_combined_dataset = CombinedDatasetEval(stft_test_dataset, steser_test_dataset)
    test_loader = DataLoader(
        test_combined_dataset, batch_size=batch_size_eval, shuffle=False, num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )

    # 3. 计算已知类原型和阈值
    class_prototypes, softmax_thresholds, distance_thresholds = compute_class_thresholds(
        model, train_loader, device, softmax_percentile=1, distance_percentile=95
    )

    # 4. 类别名称
    class_names_19 = [
        'A1', 'A2', 'B', 'C1', 'C2', 'D1', 'D2', 'E1', 'E2',
        'F1', 'F2', 'G1', 'G2',
        'A3(N)', 'C3(N)', 'D3(N)', 'E3(N)', 'F3(N)', 'G3(N)'
    ]
    class_names_13 = class_names_19[:13]

    # 5. 最终评估
    (cosr_accuracy, cosr_class_report, cosr_conf_matrix, cosr_preds,
     cosr_targets, test_probs_13, test_h_joint, test_stft_vectors, test_corr_vectors,
     avg_inference_time) = evaluate_cosr(
        model, test_loader, class_prototypes, softmax_thresholds,
        distance_thresholds, device, class_names_19
    )

    # 6. 绘制混淆矩阵
    plot_confusion_matrix(cosr_targets, cosr_preds, class_names_19)

    # 7. 绘制t-SNE图
    print("绘制 t-SNE 图...")
    plot_tsne(test_h_joint, cosr_targets, cosr_preds, 'test_tsne_H_joint_cosr',
              "Test Set t-SNE (H_joint Fused Space, COSR Preds)")

    # 8. 计算AUROC
    print("计算已知类的 AUROC...")
    known_mask = [target < 13 for target in cosr_targets]
    known_targets_13 = [t for t, m in zip(cosr_targets, known_mask) if m]
    known_probs_13 = [p for p, m in zip(test_probs_13, known_mask) if m]
    auroc_scores = {}
    if len(known_targets_13) > 0:
        auroc_scores = plot_auroc(np.array(known_probs_13), known_targets_13, class_names_13)
    else:
        print("测试集中没有已知类样本，跳过AUROC。")

    # 9. 计算聚类评估指标
    print("\n计算聚类评估指标 (Silhouette Score & Davies Bouldin Index)...")
    sil_score = None
    db_index = None

    # 检查数据有效性
    unique_labels = np.unique(cosr_targets)
    valid_for_clustering = (
            len(test_h_joint) > 1 and
            len(unique_labels) > 1 and
            all(np.sum(cosr_targets == lbl) >= 1 for lbl in unique_labels)
    )

    if valid_for_clustering:
        try:
            sil_score = silhouette_score(test_h_joint, cosr_targets)
            db_index = davies_bouldin_score(test_h_joint, cosr_targets)
            print(f"✅ Silhouette Score (轮廓系数): {sil_score:.4f}")
            print(f"✅ Davies Bouldin Index (戴维斯-布尔丁指数): {db_index:.4f}")
        except Exception as e:
            print(f"❌ 计算聚类指标失败: {str(e)}")
            sil_score = None
            db_index = None
    else:
        print("❌ 样本数/类别数不足，无法计算聚类指标")

    # 10. 计算模型参数和FLOPs
    print("\n计算模型参数和 FLOPs...")
    sample_stft, sample_steser, _, _ = train_combined_dataset[0]
    input_shape1 = sample_stft.shape
    input_shape2 = sample_steser.shape
    params, flops, _ = calculate_model_stats(model, input_shape1, input_shape2, device)

    # 11. 保存统计信息
    save_training_stats(avg_inference_time, params, flops, auroc_scores, sil_score, db_index)

    # 12. 打印最终统计信息
    print("\n" + "=" * 80)
    print("最终 COSR 模型统计信息 (仅使用已知类中心细分):")
    print("=" * 80)
    print(f"📊 COSR 测试集准确率 (19类): {cosr_accuracy:.4f}")
    print(f"⏱️  单样本推理时间: {avg_inference_time:.4f} ms")
    print(f"🧮 模型总参数: {params}")
    print(f"⚡ 模型FLOPs: {flops}")
    if auroc_scores:
        print(f"📈 已知类宏平均 AUROC (13类): {auroc_scores.get('macro', 0.0):.4f}")

    # 打印聚类指标
    print("\n【聚类评估指标 (基于融合特征 H_joint)】")
    if sil_score is not None:
        print(f"📏 Silhouette Score (轮廓系数): {sil_score:.4f} (越接近1越好)")
    else:
        print(f"📏 Silhouette Score (轮廓系数): 无法计算")
    if db_index is not None:
        print(f"📉 Davies Bouldin Index (戴维斯-布尔丁指数): {db_index:.4f} (越接近0越好)")
    else:
        print(f"📉 Davies Bouldin Index (戴维斯-布尔丁指数): 无法计算")
    print("=" * 80)

    # 13. 保存评估结果
    torch.save({
        'cosr_accuracy_19_class': cosr_accuracy,
        'confusion_matrix_19_class': cosr_conf_matrix,
        'class_report_19_class': cosr_class_report,
        'inference_time': avg_inference_time,
        'model_params': params,
        'model_flops': flops,
        'auroc_scores_13_class': auroc_scores,
        'class_prototypes': class_prototypes,
        'softmax_thresholds': softmax_thresholds,
        'distance_thresholds': distance_thresholds,
        'silhouette_score': sil_score,
        'davies_bouldin_index': db_index
    }, results_path)
    print(f"\nCOSR 评估结果已保存至: {results_path}")