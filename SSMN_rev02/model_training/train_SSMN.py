import torch
import numpy as np
import os
import visdom
import math
import time
import sys
import os
sys.path.append("F:\\javacode\\SSMN-main\\SSMN_rev02")
print(sys.path)
from models.SSMN import ssProto
from data_generator.Data_loader import data_generate
from my_utils.train_utils import set_seed, semi_sample_task, semi_sample_task_te
from my_utils.train_utils import weights_init, weights_init2
from my_utils.plot_utils import umap_fun2, t_sne
from my_utils import plot_utils
from my_utils.data_preprocess import save_list_to_txt

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# ==================== Hyper parameters ==================
# SKIP_loss = 0.01  # experience：0.001~0.01
SKIP_loss = 0.01   # 2021-1-21: 0.15


print(f'SKIP_loss: {SKIP_loss:.3f}')
Threshold_loss = 1e-4  # when to stop training
IMG_w, CHN = 256, 1
EPOCHS_tr = 100
EPOCHS_te = 2
EPISODES_tr = 30
EPISODES_te = 200
EPOCH_check = 1  # 10 or 30
min_protos = 0.2
loss_fun = "MILLO"  # MMD or MILLO
model_name = "DWT"  # AdpWaveletBlock or SSMN or TSKA or FilterNet 
dataset_name = "6003"  # CWRU or 6003
# ==================== visdom init =====================
vis = visdom.Visdom(env='yancy_env')
if not vis.check_connection():
    print('Visdom server is not running. Please start it first.')
    exit()
# ==================== train and test =====================
class SSMN_trainer:
    def __init__(self):
        self.model = ssProto(img_w=IMG_w, device=device).to(device)

    def training(self, train_x, var_x, shot, num_unlabel_ratios, model_path):
        # ============== model initial =========
        torch.autograd.set_detect_anomaly(True)
        self.model.apply(weights_init2)
        optim_SGD = torch.optim.SGD(self.model.parameters(), lr=0.2, momentum=0.99)  # lr: 0.1-0.2, momentum:0.9
        # optim_SGD = torch.optim.SGD(self.model.parameters(), lr=0.1, momentum=0.5)  # lr: 0.1-0.2, momentum:0.5
        optim_Adam = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optim_SGD, gamma=0.96)
        # lr=lr∗gamma^epoch
        optimizer = optim_SGD
        # optimizer = optim_Adam
        optional_lr = SKIP_loss

        # ------ data -------
        n_way = train_x.shape[0]
        train_x, unlabel_train_x = self.split_task(train_x, 
                                                   math.floor(train_x.shape[1] * num_unlabel_ratios))
        var_x, unlabel_var_x = self.split_task(var_x, 
                                               math.floor(var_x.shape[1] * num_unlabel_ratios))
        print('train_x.shape:', train_x.shape)
        print('unlabel_train_x.shape:', unlabel_train_x.shape)
        print('var_x.shape', var_x.shape)
        print('unlabel_var_x.shape', unlabel_var_x.shape)
        print('(n_way, shot, data_len)==> ', (n_way, shot, IMG_w))
        print('(n_way, train_x_num_unlabel, var_x_num_unlabel, data_len) ==> ', (n_way, unlabel_train_x.shape[1], var_x.shape[1], IMG_w))
        print("---------------------Training----------------------\n")
        avg_ls = torch.zeros([EPISODES_tr]).to(device)
        loss = []
        tar_ac_list = []
        opt_flag = False
        counter = 0

        for ep in range(EPOCHS_tr):
            for epi in range(EPISODES_tr):
                support, query, unlabel, label_train = semi_sample_task(
                    tasks = train_x, 
                    un_task = unlabel_train_x, 
                    way = n_way,
                    shot = shot, 
                    n_u = 5 * shot, 
                    DIM = IMG_w, 
                    CHN = CHN, 
                    shuffle_nc = None)
                support_var, query_var, unlabel_var, label_val = semi_sample_task_te(  
                    tasks = var_x, 
                    un_task = unlabel_var_x, 
                    way = n_way,
                    shot = shot, 
                    n_u = 5 * shot, 
                    DIM = IMG_w, 
                    CHN = CHN, 
                    shuffle_nc = None)

                optimizer.zero_grad()
                losses, ls_ac, *_ = self.model.forward(nc = n_way, 
                                                      x_s = support,
                                                      x_u = unlabel, 
                                                      x_q = query, 
                                                      vis = vis,
                                                      loss = loss_fun,
                                                      min_protos = min_protos,
                                                      label = label_train,
                                                      model = model_name)
                losses.backward()
                optimizer.step()
                ls, ac = ls_ac['loss'], ls_ac['acc']

                with torch.no_grad():
                    self.model.eval()
                    _, tar_ls_ac, *_ = self.model.forward(nc = n_way, 
                                                        x_s = support_var,
                                                        x_u = unlabel_var, 
                                                        x_q = query_var, 
                                                        vis = vis,
                                                        loss = loss_fun,
                                                        min_protos = min_protos,
                                                        label = label_val,
                                                        model = model_name)
                    self.model.train()
                tar_ls, tar_ac = tar_ls_ac['loss'], tar_ls_ac['acc']
                avg_ls[epi] = ls
                loss.append(ls)

                if (epi + 1) % 5 == 0:
                    vis.line(Y=[[ac, tar_ac]], X=[counter],
                             update=None if counter == 0 else 'append', win='Acc_ssmn',
                             opts=dict(legend=['Acc_src', 'Acc_tar'], title='Acc_ssmn'))
                    vis.line(Y=[[ls, tar_ls]], X=[counter],
                             update=None if counter == 0 else 'append', win='Loss_ssmn',
                             opts=dict(legend=['loss_src', 'loss_tar'], title='Loss_ssmn'))
                    counter += 1
                # vis.line(Y=[[ls]], X=[counter],
                #          update='append', win='trLoss_ssmn',
                #          opts=dict(legend=['loss_src'], title='trLoss_ssmn'))
                # counter += 1
                if (epi + 1) % 10 == 0:
                    print('[{}/{}][{}/{}]\tloss: {:.6f}\tacc: {:.6f}'.format(
                        ep + 1, EPOCHS_tr, epi + 1, EPISODES_tr, ls, ac))
                    tar_ac_list.append(tar_ac)

            scheduler.step()
            ls_ = torch.mean(avg_ls).to(device).item()
            if ls_ < optional_lr and opt_flag is False:
                optimizer = optim_Adam
                print(f'\nAvgLoss {ls_:.4f}\tOptimizer: SGD ==> Adam\n')
                opt_flag = True
            else:
                print(f'[{ep + 1}/{EPOCHS_tr}] avg_loss: {ls_:.4f}\n')

            if ep + 1 >= EPOCH_check and (ep + 1) % 50 == 0:
                order = input(f"Stop training ? (Epoch {ep + 1}) Y/N\n")
                order = order == 'Y' or order == 'y'
            else:
                order = False
            if ls_ < 0.5 * Threshold_loss and order:
                print('[ep %d] => loss = %.8f < %f' % (ep + 1, ls_, Threshold_loss))
                break
            elif order:
                print('[ep %d] => loss = %.8f' % (ep + 1, ls_))
                break
        save_list_to_txt(tar_ac_list,
                         save_path=os.path.join(r'F:\javacode\SSMN-main\training_log', f'tar_ac_list_{model_name}_{loss_fun}_{IMG_w}.csv'))
        print('train finished!')
        order = input(f"Save Model ? Y/N\n")
        order = order == 'Y' or order == 'y'
        if order:
            torch.save(self.model.state_dict(), model_path)
            print('This model saved at', model_path)
        # ====== store the loss ========
        # loss_path = r'C:\Users\20996\Desktop\SSMN_revision\training_model\SSMN\Loss_file\SGD_lr0.2_900.npy'
        # if not os.path.exists(loss_path):
        #     np.save(loss_path, loss)
        #     print(f'\nSaved loss in [{loss_path}]\n')

    def testing(self, test_x, shot, num_unlabel_ratios, model_path):
        # ------ data -------
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
        print(f'Model.eval(): {not self.model.training}')
        n_way = test_x.shape[0]
        test_x, unlabel_test_x = self.split_task(test_x, math.floor(test_x.shape[1] * num_unlabel_ratios))

        print('test_x.shape', test_x.shape)
        print('unlabel_test_x', unlabel_test_x.shape)
        print('(n_way, shot, data_len)==> ', (n_way, shot, IMG_w))
        print('(n_way, unlabel_test_x, data_len) ==> ', (n_way, unlabel_test_x.shape[1], IMG_w))
        print("---------------------Testing----------------------\n")
        counter = 0
        avg_acc = []
        avg_loss = []
        test_time = []
        hq_t_sne = []
        t_sne_labels = []
        confusion_matrix = torch.zeros((n_way, n_way), dtype=torch.int32)   
        cm = False

        for ep in range(EPOCHS_te):
            acc_avg_ep = []
            loss_avg_ep = []
            time_ep = []
            for epi in range(EPISODES_te):
                support_test, query_test, unlabel_test, label_test = semi_sample_task_te(  # should be: semi_sample_task_te
                                                                                        tasks = test_x, 
                                                                                        un_task = unlabel_test_x, 
                                                                                        way = n_way,
                                                                                        shot = shot, 
                                                                                        n_u = 5 * shot, 
                                                                                        DIM = IMG_w, 
                                                                                        CHN = CHN, 
                                                                                        shuffle_nc = None)

                cm = True if (epi + 1) % 10 == 0 else False
                with torch.no_grad():
                    t0 = time.time()
                    _, tar_ls_ac, logits, y_hat, logits_labels = self.model.forward(nc = n_way,
                                                                                    x_s = support_test,
                                                                                    x_u = unlabel_test,
                                                                                    x_q = query_test,
                                                                                    vis = vis,
                                                                                    cm = cm,
                                                                                    loss = loss_fun,
                                                                                    min_protos = min_protos,
                                                                                    label = label_test,
                                                                                    model = model_name)
                    t1 = time.time()
                if ep == 0 and epi < 6:
                    hq_t_sne.append(logits)
                    t_sne_labels.append(logits_labels)
                if ep == 1:
                    for real_class in range(n_way):
                        for pred in y_hat[real_class]:
                            confusion_matrix[real_class, pred] += 1
                ls, ac = tar_ls_ac['loss'], tar_ls_ac['acc']
                acc_avg_ep.append(ac)
                loss_avg_ep.append(ls)
                time_ep.append(t1 - t0)

                if (epi + 1) % 100 == 0:
                    print(f'[{ep + 1}/{EPOCHS_te}][{epi + 1}/{EPISODES_te}]\t'
                          f'avg_loss: {np.mean(loss_avg_ep):.8f}\t'
                          f'avg_acc:{np.mean(acc_avg_ep):.8f}')
                vis.line(Y=[[ac, ls]], X=[counter],
                         update=None if counter == 0 else 'append', win='test_ssmn',
                         opts=dict(legend=['accuracy', 'loss'], title='test_ssmn'))
                counter += 1
            avg_acc.append(np.mean(acc_avg_ep))
            avg_loss.append(np.mean(loss_avg_ep))
            test_time.append(np.mean(time_ep) / shot * 200)
            print('[{}/{}]\tavg_time: {:.4f}\tavg_loss: {:.6f}\tavg_acc: {:.4f}'.
                  format(ep + 1, EPOCHS_te, test_time[-1], avg_loss[-1], avg_acc[-1]))
        avg_acc = np.mean(avg_acc)
        avg_loss = np.mean(avg_loss)
        avg_time = np.mean(test_time)
        hq_t_sne = torch.concat(hq_t_sne, axis = 0) if len(hq_t_sne) > 0 else None
        t_sne_labels = torch.concat(t_sne_labels, axis = 0) if len(t_sne_labels) > 0 else None
        print('\n------------------------Average Test Result----------------------------')
        print(f'Average Time: {avg_time:.4f}\tAverage Loss: {avg_loss:.6f}'
              f'\tAverage Accuracy: {avg_acc:.4f}\n')
        return hq_t_sne, confusion_matrix, t_sne_labels

    @staticmethod
    def split_task(tasks, shot_unlabel):
        print(tasks.shape)
        index = shot_unlabel
        task_un = tasks[:, index:]
        task_s_q = tasks[:, :index]
        return task_s_q, task_un


def get_data_CW_10way(n_cls, examples, ratios_list):
    loader = data_generate()
    # CW: NC, IF, OF, RoF
    train_x, test_x, val_x = loader.CW_10way(way = n_cls, 
                                      examples = examples, 
                                      order = 0, 
                                      split_ratios = ratios_list, 
                                      normalize = True,
                                      data_len = IMG_w, 
                                      label = False, 
                                      shuffle = False)
    return train_x, test_x, val_x

def get_data_6003_12way(n_cls, examples, ratios_list):
    loader = data_generate()
    train_x, test_x, val_x = loader._6003_12way(way = n_cls, 
                                        examples = examples, 
                                        order = 0, 
                                        split_ratios = ratios_list, 
                                        normalize = True,
                                        data_len = IMG_w, 
                                        label = False, 
                                        shuffle = False)
    return train_x, test_x, val_x


if __name__ == "__main__":
    shot = 5
    # for time computation
    # shot = 10  # for t-SNE
    num_unlabel_ratios = 0.40
    sampling_number = 300
    Training_ratios = 0.7 # 训练集占比
    testing_ratios = 0.15 # 测试集占比
    valing_ratios = 0.15  # 验证集占比
    ratios = [Training_ratios,testing_ratios,valing_ratios]
    num_train = 30  # number of samples per class
    model_dir = r'F:\\javacode\\SSMN-main'
    model_f = os.path.join(model_dir, f'SSMN_CWRU_'+f'{IMG_w}')
    print('The model path', model_f)
    if not os.path.exists(model_dir):
        print('Root dir [{}] does not exist.'.format(model_dir))
        exit()
    else:
        print('File exist?', os.path.exists(model_f))

    set_seed(0)
    if dataset_name == "CWRU":
        way = 10
        train_x, test_x, val_x = get_data_CW_10way(n_cls=way, 
                                examples = sampling_number, 
                                ratios_list = ratios)
    elif dataset_name == "6003":
        way = 12
        train_x, test_x, val_x = get_data_6003_12way(n_cls=way, 
                                examples = sampling_number, 
                                ratios_list = ratios)
    print(train_x.shape)
    print(test_x.shape)
    print(val_x.shape)
    trainer = SSMN_trainer()

    trainer.training(train_x = train_x, 
                    var_x = val_x,
                    shot = shot,
                    num_unlabel_ratios = num_unlabel_ratios,
                    model_path = model_f)

    hq_tsne, confusion_matrix, t_sne_labels = trainer.testing(test_x = test_x,
                                                shot = shot,
                                                num_unlabel_ratios = num_unlabel_ratios,
                                                model_path = model_f)
    confusion_matrix_order = input("Plot confusion matrix fig? Y/N\n")
    if confusion_matrix_order == 'Y' or confusion_matrix_order == 'y':
        print('Plotting confusion matrix...')
        plot_utils.plot_confusion_matrix(confusion_matrix = confusion_matrix.cpu().numpy())
    tsne_order = input("Plot t-SNE fig? Y/N\n")
    if tsne_order == 'Y' or tsne_order == 'y':
        print('Plotting t-SNE...')
        plot_utils.plot_tsne(hq_tsne = hq_tsne.cpu().numpy(),
                            n_class = way,
                            true_labels = t_sne_labels.cpu().numpy(),
                            model_name = model_name + loss_fun + f'_{IMG_w}',
                            save_path = r"F:\javacode\SSMN-main\training_log\CWRU_training_log"
                            )
