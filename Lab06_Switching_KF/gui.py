import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import json
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from model import Experiment,MODES,NAMES,UNITS,SIGMA,default_sensors,validate_sensors,export
from plots import graphs,trajectory

class App:
    def __init__(self,root):
        self.root=root;root.title('12-state quadrotor • Switching KF versus KF')
        root.geometry('1180x840');self.playing=False;self.timer=None;self.live=None
        self.sensor_config=default_sensors()
        self.mult=tk.DoubleVar(value=1);self.rf=tk.StringVar(value='1');self.seed=tk.StringVar(value='7')
        top=ttk.Frame(root,padding=10);top.pack(fill='x')
        ttk.Label(top,text='Process noise σ multiplier').pack(side='left')
        tk.Scale(top,from_=1,to=100,resolution=1,orient='horizontal',variable=self.mult,length=320).pack(side='left')
        for k in [1,10,100]:ttk.Button(top,text=f'{k}×',command=lambda v=k:self.mult.set(v)).pack(side='left')
        ttk.Label(top,text='  Sensor covariance:').pack(side='left')
        ttk.Combobox(top,textvariable=self.rf,values=['1','2','4','8'],state='readonly',width=3).pack(side='left')
        ttk.Label(top,text=' ×R   Seed:').pack(side='left');ttk.Entry(top,textvariable=self.seed,width=6).pack(side='left')
        bar=ttk.Frame(root,padding=5);bar.pack(fill='x')
        for label,fn in [('New / Reset',self.reset),('Step',self.step),('Play / Pause',self.play),
                         ('Run to end',self.finish),('Live 3D',self.open_live),('Sensor models',self.sensors),
                         ('Export',self.save),('Save graph',self.save_graph)]:
            ttk.Button(bar,text=label,command=fn).pack(side='left',padx=2)
        ttk.Label(root,text='Settings apply on New / Reset. Q(k) = diag((kσ)²) = k²Q(1). Sensor covariance is controlled separately.',
                  padding=5).pack(anchor='w')
        self.status=tk.StringVar();ttk.Label(root,textvariable=self.status,padding=6).pack(fill='x')
        self.book=ttk.Notebook(root);self.book.pack(fill='both',expand=True)
        self.figures={};self.canvases={};self.frames={}
        for name in ['Position','Velocity','Attitude','Rates','Modes','RMSE']:
            frame=ttk.Frame(self.book);self.book.add(frame,text=name);self.frames[name]=frame
            fig=Figure(figsize=(9,6),layout='constrained');canvas=FigureCanvasTkAgg(fig,frame)
            canvas.get_tk_widget().pack(fill='both',expand=True)
            self.figures[name]=fig;self.canvases[name]=canvas
        frame=ttk.Frame(self.book);self.book.add(frame,text='Live data')
        cols=['Step','Time','True mode','SKF mode','Correct?','P(H)','P(F)','P(T)','P(C)','KF position error (m)','SKF position error (m)']
        self.table=ttk.Treeview(frame,columns=cols,show='headings')
        for c in cols:self.table.heading(c,text=c);self.table.column(c,width=100,stretch=False)
        sy=ttk.Scrollbar(frame,command=self.table.yview);sy.pack(side='right',fill='y')
        sx=ttk.Scrollbar(frame,orient='horizontal',command=self.table.xview);sx.pack(side='bottom',fill='x')
        self.table.configure(yscrollcommand=sy.set,xscrollcommand=sx.set);self.table.pack(fill='both',expand=True)
        self.book.bind('<<NotebookTabChanged>>',lambda _:self.draw())
        root.protocol('WM_DELETE_WINDOW',self.close);self.reset()
    def pause(self):
        self.playing=False
        if self.timer is not None:self.root.after_cancel(self.timer);self.timer=None
    def reset(self):
        try:exp=Experiment(self.mult.get(),int(self.rf.get()),int(self.seed.get()),self.sensor_config)
        except Exception as e:messagebox.showerror('Settings',str(e));return
        self.pause();self.exp=exp;self.table.delete(*self.table.get_children());self.draw()
    def step(self):
        r=self.exp.step()
        if r is None:self.pause();return
        row=[r['t']+1,f"{r['time']:.1f}",MODES[r['mode']],MODES[r['chosen']],str(r['mode']==r['chosen']),
             *[f'{p:.4f}' for p in r['prob']],
             *[f"{np.linalg.norm(r[name][:3]-r['truth'][:3]):.4f}" for name in ['KF','SKF']]]
        item=self.table.insert('',tk.END,values=row);self.table.see(item);self.draw()
    def tick(self):
        self.timer=None
        if not self.playing:return
        self.step()
        if self.playing:self.timer=self.root.after(100,self.tick)
    def play(self):
        if self.playing:self.pause()
        else:self.open_live();self.playing=True;self.tick()
    def finish(self):
        self.pause()
        # Compute first, then populate the table once.
        while len(self.exp.records)<160:
            r=self.exp.step()
            self.table.insert('',tk.END,values=[r['t']+1,f"{r['time']:.1f}",MODES[r['mode']],MODES[r['chosen']],
                str(r['mode']==r['chosen']),*[f'{p:.4f}' for p in r['prob']],
                *[f"{np.linalg.norm(r[n][:3]-r['truth'][:3]):.4f}" for n in ['KF','SKF']]])
        self.draw()
    def draw(self):
        if not hasattr(self,'exp'):return
        name=self.book.tab(self.book.select(),'text')
        if name in self.figures:
            graphs(self.figures[name],self.exp,name);self.canvases[name].draw_idle()
        metrics=self.exp.metrics()
        self.status.set(f'Step {len(self.exp.records)}/160 • active Q multiplier {self.exp.multiplier:g}× '
                        f'(covariance {self.exp.multiplier**2:g}×) • active R {self.exp.r_factor}×'
                        +(f" • mode accuracy {metrics['mode_accuracy_pct']:.1f}%" if metrics else ''))
        if self.live is not None:
            trajectory(self.live_ax,self.exp);self.live_canvas.draw_idle()
    def open_live(self):
        if self.live is not None:self.live.lift();return
        self.live=tk.Toplevel(self.root);self.live.title('Large live quadrotor trajectory');self.live.geometry('1100x850')
        try:self.live.state('zoomed')
        except tk.TclError:pass
        bar=ttk.Frame(self.live);bar.pack(fill='x')
        for label,fn in [('Play / Pause',self.play),('Step',self.step),('Graphs / data',self.root.lift)]:
            ttk.Button(bar,text=label,command=fn).pack(side='left')
        self.live.bind('<F11>',lambda _:self.live.attributes('-fullscreen',not self.live.attributes('-fullscreen')))
        self.live.bind('<Escape>',lambda _:self.live.attributes('-fullscreen',False))
        fig=Figure(figsize=(10,8),layout='constrained');self.live_ax=fig.add_subplot(111,projection='3d')
        self.live_canvas=FigureCanvasTkAgg(fig,self.live);self.live_canvas.get_tk_widget().pack(fill='both',expand=True)
        self.live.protocol('WM_DELETE_WINDOW',self.close_live);self.draw()
    def close_live(self):
        self.pause();self.live.destroy();self.live=None
    def sensors(self):
        self.pause();win=tk.Toplevel(self.root);win.title('Mode-specific sensor models');win.geometry('650x420')
        ttk.Label(win,text='Each mode has its own H (4×12) and R. Defaults match the PDF.\n'
                  'Edit noise standard deviations below, or load JSON to edit H as well.',padding=10).pack()
        frame=ttk.Frame(win);frame.pack();entries={}
        for j,label in enumerate(['Mode','σ channel 1','σ channel 2','σ channel 3','σ channel 4']):
            ttk.Label(frame,text=label).grid(row=0,column=j,padx=8)
        for i,m in enumerate(MODES):
            ttk.Label(frame,text=m).grid(row=i+1,column=0);entries[m]=[]
            for j,value in enumerate(self.sensor_config[m]['std']):
                v=tk.StringVar(value=str(value));entries[m].append(v)
                ttk.Entry(frame,textvariable=v,width=10).grid(row=i+1,column=j+1,pady=8)
        def apply():
            try:
                config=json.loads(json.dumps(self.sensor_config))
                for m in MODES:config[m]['std']=[float(v.get()) for v in entries[m]]
                validate_sensors(config);self.sensor_config=config;win.destroy();self.reset()
            except Exception as e:messagebox.showerror('Sensor model',str(e),parent=win)
        def load():
            path=filedialog.askopenfilename(filetypes=[('JSON','*.json')],parent=win)
            if path:
                try:
                    config=validate_sensors(json.loads(Path(path).read_text()))
                    self.sensor_config=config;win.destroy();self.reset()
                except Exception as e:messagebox.showerror('Sensor JSON',str(e),parent=win)
        ttk.Button(win,text='Apply and reset',command=apply).pack(pady=10)
        ttk.Button(win,text='Load H / std JSON',command=load).pack()
        ttk.Label(win,text='Default channels: x, y, z (metres), yaw (radians).\n'
                  'Ordinary KF always assumes the hover sensor model. SKF tests all four.').pack(pady=10)
    def save(self):
        folder=filedialog.askdirectory()
        if folder:
            try:export(self.exp,folder);messagebox.showinfo('Export','Saved data.csv, rmse.csv and results.json (including detection delays).')
            except Exception as e:messagebox.showerror('Export',str(e))
    def save_graph(self):
        name=self.book.tab(self.book.select(),'text')
        if name not in self.figures:return
        path=filedialog.asksaveasfilename(defaultextension='.png')
        if path:self.figures[name].savefig(path,dpi=160)
    def close(self):self.pause();self.root.destroy()

def main():
    root=tk.Tk();App(root);root.mainloop()
