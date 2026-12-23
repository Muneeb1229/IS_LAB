import numpy as np
from model import NAMES,UNITS,MODES

def graphs(fig,exp,kind):
    fig.clear();records=exp.records
    if not records:
        ax=fig.subplots();ax.text(.5,.5,'Press Step or Play',ha='center');return
    t=np.array([r['time'] for r in records])
    truth=np.array([r['truth'] for r in records])
    if kind=='Modes':
        ax,other=fig.subplots(2,1,sharex=True)
        probs=np.array([r['prob'] for r in records])
        for i,m in enumerate(MODES):ax.plot(t,probs[:,i],label=m)
        ax.set(ylabel='Mode probability',ylim=(0,1));ax.legend(ncol=4)
        other.step(t,[r['mode'] for r in records],where='post',label='True',color='black')
        other.step(t,[r['chosen'] for r in records],where='post',label='SKF',ls='--')
        other.set_yticks(range(4),MODES);other.set(xlabel='Time (s)',ylabel='Mode');other.legend()
    elif kind=='RMSE':
        axes=fig.subplots(2,2)
        metrics=exp.metrics()
        for ax,ids in zip(axes.flat,([0,1,2],[3,4,5],[6,7,8],[9,10,11])):
            x=np.arange(3)
            for name,shift,color in [('KF',-.18,'#e87914'),('SKF',.18,'#2563eb')]:
                ax.bar(x+shift,np.array(metrics[name])[ids],.36,label=name,color=color)
            ax.set_xticks(x,[NAMES[i] for i in ids]);ax.set_ylabel('RMSE ('+UNITS[ids[0]]+')');ax.legend()
    else:
        ids={'Position':[0,1,2],'Velocity':[3,4,5],'Attitude':[6,7,8],'Rates':[9,10,11]}[kind]
        axes=fig.subplots(3,1,sharex=True)
        for ax,i in zip(axes,ids):
            ax.plot(t,truth[:,i],label='True',color='black',lw=1.8)
            for name,color in [('KF','#e87914'),('SKF','#2563eb')]:
                ax.plot(t,[r[name][i] for r in records],label=name,color=color)
            # Only plot a raw reading as a state if it is exactly a selector of that state.
            for j in range(4):
                selector=np.eye(12)[i]
                if all(np.array_equal(m[3][j],selector) for m in exp.models):
                    ax.scatter(t,[r['z'][j] for r in records],s=7,alpha=.25,label='Measured')
            ax.set_ylabel(f'{NAMES[i]} ({UNITS[i]})');ax.legend(ncol=4,fontsize=8)
        axes[-1].set_xlabel('Time (s)')
    for ax in fig.axes:
        ax.grid(alpha=.2)
        if kind!='RMSE':
            for switch in [3,7,10,13]:
                if switch<=t[-1]:ax.axvline(switch,color='gray',ls=':',alpha=.5)

def trajectory(ax,exp):
    elevation,azimuth=ax.elev,ax.azim;ax.clear()
    if exp.records:
        for name,color in [('truth','black'),('KF','#e87914'),('SKF','#2563eb')]:
            p=np.array([r[name][:3] for r in exp.records])
            ax.plot(*p.T,color=color,label='True' if name=='truth' else name)
            ax.scatter(*p[-1],color=color,s=55)
        ax.legend()
    ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='z (m)',title='Quadrotor trajectory • true / KF / SKF')
    ax.view_init(elevation,azimuth)
