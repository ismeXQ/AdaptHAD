import torch
import os
import argparse
import time
from tqdm import tqdm

from modules.utils import HAD100_reader,build_data_loader,data_augment
from modules.model import HADNet,SparsityModule,DBLoss

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



def get_arguments():
    parser = argparse.ArgumentParser(description='AdaptHAD')
    # ------ Dataset path ------
    parser.add_argument('--data_dir', type=str, default='./datasets/HAD100/')
    parser.add_argument('--pt_path', type=str, default='./checkpoints/')
    parser.add_argument('--data_name', type=str, default='aviris_ng')
    # ------ Model paramters ------
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--emb_dim', type=int, default=16)
    parser.add_argument('--num_heads', type=int, default=4)
    # ------ Hyperparamters ------
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--train_epoch', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=1024)     # 512   default=4096
    parser.add_argument('--ratio_range', type=list, default=[(0.0, 1.0)])
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--patience', type=int, default=7)
    args = parser.parse_args()
    return args



def train(args,model,train_loader):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-4)
    db_loss = DBLoss().to(device)
    mse_loss = torch.nn.MSELoss().to(device)
    sampler = SparsityModule(args.k)

    wait = 0
    best_loss = float('inf')
    start = time.time()
    for ep in range(args.train_epoch):
        model.train()
        loss_list = []
        for data in tqdm(train_loader):
            optimizer.zero_grad()
            # (a) ASM
            _, roi_indices = sampler(data)
            ori_data = data
            ori_data = torch.reshape(ori_data,[-1,1,ori_data.shape[-1]])
            ori_mean = torch.mean(ori_data,dim=0,keepdim=True)
            mask = torch.ones(data.shape[0], dtype=torch.bool).to(device)
            mask[roi_indices] = 0
            pos_data = data[mask]
            ori_neg = data[roi_indices,:,:]
            # (b) DAM
            neg_data = data_augment(ori_neg,args.ratio_range,pos_data.shape[0])
            # (c) CAN
            out_ori, rec_ori = model(ori_mean)
            out_pos, rec_pos = model(pos_data)
            out_neg, rec_neg = model(neg_data)
            # loss
            loss_mse = mse_loss(ori_mean,rec_ori) + mse_loss(pos_data,rec_pos) + mse_loss(neg_data,rec_neg)
            loss_db = db_loss(out_ori, out_pos, out_neg)
            loss = loss_mse + loss_db
            loss_list.append(loss.item())
            loss.backward()
            optimizer.step()
        mean_loss = sum(loss_list)/len(loss_list)
        if (ep+1)%1 == 0:
            print('Epoch[{}/{}],      mean_loss: {:.8f}      current_lr: {:.8f}'.format(ep+1, args.train_epoch, mean_loss, scheduler.get_last_lr()[0]))
        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(model.state_dict(), args.pt_path + f'model_layer{args.layers}_embdim{args.emb_dim}_head{args.num_heads}_k{args.k}.pt')
            f = open(args.pt_path+'log.txt', 'a')
            print('epoch[{}/{}]      best_loss: {:.8f}     current_lr: {:.8f}'.format(ep+1, args.train_epoch, best_loss, scheduler.get_last_lr()[0]), file=f)
            f.close()
            wait = 0  
        else:
            wait += 1
        if wait>args.patience or ep>args.train_epoch:
            break
        scheduler.step() 
        torch.cuda.empty_cache() 
    print('training time: ',time.time()-start)



def main():
    torch.manual_seed(42)
    args = get_arguments()

    if not os.path.exists(args.pt_path):
        os.makedirs(args.pt_path)

    f = open(args.pt_path+'/log.txt', 'w')
    print(args, file=f)
    f.close()

    data_path = os.path.join(args.data_dir, args.data_name)
    train_dataset = HAD100_reader(data_path, device)
    train_loader = build_data_loader(train_dataset, args.batch_size, shuffle=True)

    model = HADNet(args.emb_dim, args.layers, args.num_heads, args.k).to(device)
    train(args, model, train_loader)

    print("====> The training has finished. ")

   

if __name__ == '__main__':
    main()



