"""Desktop teaching GUI. Workers compute; only the Tk thread touches widgets."""
import csv
import queue
import threading
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from model import Maze,validate_maze,generate_run,shortest_path,build_sensor_vectors,random_case
from inference import marginals,cardinal_plot_path
from experiments import analyse,monte_carlo
import config as C

class App:
    comparison_columns=('t','Method','Actual A','Actual B','Estimated A','Estimated B',
                        'Error A (%)','Error B (%)','Chosen W','X hypothesis','Correct?')
    detail_columns=('t','true A','true B','e1','e2','true W','filter W','smooth W',
                    'Viterbi W','P(X)','filter A','filter B','smooth A','smooth B',
                    'Viterbi A','Viterbi B','smooth error A (%)','smooth error B (%)',
                    'Viterbi error A (%)','Viterbi error B (%)','smooth X hypothesis',
                    'Viterbi X hypothesis','smooth W correct','Viterbi W correct',
                    'A match','B match','W match')

    @staticmethod
    def cell(p):
        return tuple(int(x) if float(x).is_integer() else round(float(x),3) for x in p)

    @staticmethod
    def boolean(value):
        return 'True' if value else 'False'

    def __init__(self,root):
        self.root=root; root.title('Anonymous agents • HMM Data Association Lab')
        root.geometry('1500x940'); self.maze=validate_maze(Maze()); self.events=queue.Queue()
        self.busy=False; self.playing=False; self.records=[]; self.data=None; self.t=0
        self.cancel=threading.Event(); self.generation=0; self.history=[]
        style=ttk.Style(); style.theme_use('clam')
        style.configure('TButton',padding=5); style.configure('TLabel',font=('Segoe UI',10))
        sidebar=ttk.Frame(root);sidebar.pack(side='left',fill='y')
        scroll=tk.Canvas(sidebar,width=290,highlightthickness=0);scroll.pack(side='left',fill='y')
        bar=ttk.Scrollbar(sidebar,orient='vertical',command=scroll.yview);bar.pack(side='right',fill='y')
        scroll.configure(yscrollcommand=bar.set)
        left=ttk.Frame(scroll,padding=10);scroll.create_window((0,0),window=left,anchor='nw')
        left.bind('<Configure>',lambda e:scroll.configure(scrollregion=scroll.bbox('all')))
        ttk.Label(left,text='TWO AGENTS\nAnonymous observations',font=('Segoe UI',16,'bold')).pack(anchor='w')
        self.vars={}
        for label,default in [('Motion ε',C.EPS_M),('Sensor ε',C.EPS_S),('Assumed motion ε',C.EPS_M),('Assumed sensor ε',C.EPS_S),('Max steps',C.MAX_STEPS),('Seed',C.SEED),('Lag (blank = full)',''),('Speed ms',C.SPEED_MS),('MC runs',C.MC_RUNS),('H stay probability',.5)]:
            row=ttk.Frame(left); row.pack(fill='x',pady=2)
            ttk.Label(row,text=label,width=20).pack(side='left')
            v=tk.StringVar(value=str(default)); self.vars[label]=v
            ttk.Entry(row,textvariable=v,width=9).pack(side='right')
            if label in ('Motion ε','Sensor ε'):
                ttk.Scale(left,from_=C.EPS_MIN,to=(C.SENSOR_EPS_MAX if label=='Sensor ε' else C.EPS_MAX),variable=v).pack(fill='x')
        self.known=tk.BooleanVar(); self.expected=tk.BooleanVar(); self.god=tk.BooleanVar(value=False)
        self.truthshow=tk.BooleanVar(value=True); self.heat=tk.BooleanVar(value=True)
        for text,var in [('u known (debug)',self.known),('Expected position',self.expected),('God view: reveal sources',self.god),('Ground truth paths',self.truthshow),('Belief heatmaps',self.heat)]:
            ttk.Checkbutton(left,text=text,variable=var,command=self.redraw).pack(anchor='w')
        self.show={}
        for name in ('Filter','Smooth','Viterbi'):
            self.show[name]=tk.BooleanVar(value=name in ('Smooth','Viterbi'))
            ttk.Checkbutton(left,text=name+' estimated path',variable=self.show[name],command=self.redraw).pack(anchor='w')
        self.scenario=tk.StringVar(value='Overlapping')
        for name in C.SCENARIOS:
            ttk.Button(left,text=name,command=lambda n=name:self.preset(n)).pack(fill='x')
        ttk.Label(left,text='Original map fixed • 42 free cells',wraplength=260).pack()
        self.cell_choices={f'({int(r)}, {int(c)})':(int(r),int(c)) for r,c in self.maze.coords}
        self.endpoint_vars=[]
        for label in ('Start A','Goal A','Start B','Goal B'):
            row=ttk.Frame(left);row.pack(fill='x',pady=2)
            ttk.Label(row,text=label,width=10).pack(side='left')
            var=tk.StringVar();self.endpoint_vars.append(var)
            menu=ttk.Combobox(row,textvariable=var,values=list(self.cell_choices),state='readonly',width=14,height=12)
            menu.pack(side='right');menu.bind('<<ComboboxSelected>>',self.select_endpoints)
        ttk.Button(left,text='Random starts / goals',command=self.random_scenario).pack(fill='x')
        self.clickmode=tk.StringVar(value='Explore sensor')
        ttk.Combobox(left,textvariable=self.clickmode,values=['Explore sensor'],state='readonly').pack(fill='x')
        self.location=ttk.Label(left,text='',wraplength=260); self.location.pack()
        for names in [('New Run','Step'),('Play / Pause','Run to end'),('Reset',),('Export CSV','Save PNG'),('Monte Carlo','Cancel job')]:
            row=ttk.Frame(left); row.pack(fill='x')
            callbacks={'New Run':self.new,'Step':self.step,'Play / Pause':self.play,'Run to end':self.to_end,'Reset':self.reset,'Load maze':self.load,'Export CSV':self.export,'Save PNG':self.png,'Monte Carlo':self.mc,'Cancel job':self.cancel.set}
            for name in names: ttk.Button(row,text=name,command=callbacks[name]).pack(side='left',expand=True,fill='x')
        self.status=tk.StringVar(value='Ready'); ttk.Label(left,textvariable=self.status,wraplength=260).pack(pady=5)
        self.progress=ttk.Progressbar(left); self.progress.pack(fill='x')
        self.book=ttk.Notebook(root); self.book.pack(fill='both',expand=True)
        self.figures={}; self.canvases={}
        for name in ('Live Run','Hypothesis','Metrics','Sensor Model Explorer','Monte Carlo'):
            frame=ttk.Frame(self.book); self.book.add(frame,text=name)
            if name=='Live Run':
                live=ttk.LabelFrame(frame,text='Live path comparison • points separated by gaps are disconnected estimates, not movement')
                live.pack(side='bottom',fill='x')
                ttk.Label(live,text='Error (%) = 100 × Manhattan distance / maximum free-cell Manhattan distance.  '
                          'Path mean averages all received steps. Filter = Smooth at newest step (no future data yet).  X=True: e1→A, e2→B; X=False: reverse. Correct? = matches truth.',
                          wraplength=1000).pack(anchor='w')
                self.live_table=ttk.Treeview(live,columns=self.comparison_columns,show='headings',height=5)
                for c in self.comparison_columns:
                    self.live_table.heading(c,text=c)
                    self.live_table.column(c,width=100 if c not in ('t','Error A (%)','Error B (%)') else 65,stretch=False)
                sy=ttk.Scrollbar(live,orient='vertical',command=self.live_table.yview)
                sy.pack(side='right',fill='y')
                sx=ttk.Scrollbar(live,orient='horizontal',command=self.live_table.xview)
                sx.pack(side='bottom',fill='x')
                self.live_table.configure(yscrollcommand=sy.set,xscrollcommand=sx.set)
                self.live_table.pack(fill='x')
                self.live_table.tag_configure('match',background='#def5e7')
                self.live_table.tag_configure('miss',background='#ffe3e3')
            fig=Figure(figsize=(11,7),dpi=100,layout='constrained'); canvas=FigureCanvasTkAgg(fig,frame); canvas.get_tk_widget().pack(fill='both',expand=True)
            self.figures[name]=fig; self.canvases[name]=canvas
        self.canvases['Live Run'].mpl_connect('button_press_event',self.click)
        self.canvases['Sensor Model Explorer'].mpl_connect('button_press_event',self.click)
        tableframe=ttk.Frame(self.book); self.book.insert(3,tableframe,text='Tables')
        ttk.Label(tableframe,text='All cells use (row, column), zero-based. Errors in % of maximum free-cell Manhattan distance; X hypothesis = True for X, False for Y. One Viterbi-selected global label alignment per prefix.').pack()
        cols=self.detail_columns
        self.columns=cols; self.table=ttk.Treeview(tableframe,columns=cols,show='headings')
        for c in cols: self.table.heading(c,text=c); self.table.column(c,width=95,stretch=False)
        sy=ttk.Scrollbar(tableframe,orient='vertical',command=self.table.yview); sy.pack(side='right',fill='y')
        sx=ttk.Scrollbar(tableframe,orient='horizontal',command=self.table.xview); sx.pack(side='bottom',fill='x')
        self.table.configure(yscrollcommand=sy.set,xscrollcommand=sx.set); self.table.pack(fill='both',expand=True)
        self.table.tag_configure('match',background='#def5e7'); self.table.tag_configure('miss',background='#ffe3e3')
        self.preset('Overlapping'); root.after(70,self.poll)
        root.protocol('WM_DELETE_WINDOW',self.close)

    def close(self): self.cancel.set(); self.root.destroy()
    def preset(self,name):
        self.locations=random_case(self.maze,name,previous=getattr(self,'locations',None))
        self.scenario.set(name); self.update_locations(); self.reset()
    def update_locations(self):
        self.location.configure(text='SA %s → GA %s\nSB %s → GB %s'%tuple(self.locations))
        for var,(r,c) in zip(self.endpoint_vars,self.locations):var.set(f'({int(r)}, {int(c)})')
    def select_endpoints(self,event=None):
        # Menus contain free cells only. Inference still receives a uniform prior,
        # not these simulator-only starts or goals.
        self.locations=[self.cell_choices[v.get()] for v in self.endpoint_vars]
        self.scenario.set('Custom');self.update_locations();self.reset()
    def random_scenario(self):
        self.locations=[tuple(c) for c in self.maze.coords[np.random.default_rng().integers(self.maze.n,size=4)]]
        self.scenario.set('Random');self.update_locations(); self.reset()
    def settings(self):
        v={k:x.get() for k,x in self.vars.items()}
        for k in ('Motion ε','Sensor ε','Assumed motion ε','Assumed sensor ε'):
            v[k]=float(v[k])
            limit=C.SENSOR_EPS_MAX if 'sensor' in k.lower() else C.EPS_MAX
            if not C.EPS_MIN<=v[k]<=limit: raise ValueError(f'{k} must be from {C.EPS_MIN:.2f} to {limit:.2f}.')
        for k in ('Max steps','Seed','Speed ms','MC runs'): v[k]=int(v[k])
        if not 1<=v['Max steps']<=500 or not 1<=v['MC runs']<=10000: raise ValueError('Steps 1–500; runs 1–10000.')
        if v['Seed']<0 or v['Speed ms']<10: raise ValueError('Seed must be nonnegative; speed at least 10 ms.')
        lag=None if not v['Lag (blank = full)'].strip() else int(v['Lag (blank = full)'])
        if lag is not None and lag<0: raise ValueError('Lag must be nonnegative.')
        sticky=float(v['H stay probability'])
        if not 0<=sticky<=1: raise ValueError('H stay probability must be 0–1.')
        h=np.array([[sticky,1-sticky],[1-sticky,sticky]])
        options=dict(eps_m=v['Assumed motion ε'],eps_s=v['Assumed sensor ε'],known=self.known.get(),lag=lag,expected=self.expected.get(),h=h)
        ids=[self.maze.index[tuple(x)] for x in self.locations]
        return v,options,[ids[0],ids[2]],[ids[1],ids[3]],h
    def reset(self):
        self.generation+=1; self.cancel.set(); self.playing=False; self.data=None; self.t=0; self.records=[]; self.history=[]
        self.status.set('Uniform prior: each slot 1/n; each (a,b,W) 1/(2n²).')
        for name in ('Hypothesis','Metrics'):
            self.figures[name].clear();self.canvases[name].draw_idle()
        self.redraw()
    def new(self):
        if self.busy: return
        try:
            v,self.options,s,g,h=self.settings()
            self.records=generate_run(self.maze,s,g,v['Max steps'],v['Motion ε'],v['Sensor ε'],v['Seed'],h)
            self.speed=v['Speed ms']; self.t=0; self.data=None; self.history=[]; self.generation+=1
            self.status.set('New run ready. Press Step or Play.'); self.redraw()
        except Exception as e: messagebox.showerror('Settings',str(e))
    def launch(self,fn):
        if self.busy: return
        self.busy=True; token=self.generation; self.cancel=threading.Event()
        def worker():
            try: self.events.put((token,'done',fn()))
            except Exception as e: self.events.put((token,'error',str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def step(self):
        if self.busy:return
        if not self.records: self.new()
        if not self.records or self.t>=len(self.records):self.playing=False;return
        t=self.t+1; records=self.records[:t]; maze=self.maze; options=self.options.copy()
        self.status.set('Computing prefix %d…'%t)
        self.launch(lambda:('step',t,analyse(maze,records,**options)))
    def play(self):
        self.playing=not self.playing
        if self.playing:self.step()
    def to_end(self):
        self.playing=True; self.speed=10; self.step()
    def poll(self):
        try:
            while True:
                token,kind,payload=self.events.get_nowait()
                if kind=='progress':
                    if token==self.generation:self.progress['value']=payload
                    continue
                self.busy=False
                if token!=self.generation:continue
                if kind=='error':self.playing=False;messagebox.showerror('Computation',payload);continue
                if payload[0]=='step':
                    _,self.t,self.data=payload
                    self.history.append({name:{k:np.asarray(m[k][-1]).mean() for k in ('error','accuracy','hypothesis')} for name,m in self.data['methods'].items()})
                    self.redraw()
                    if self.playing:self.root.after(self.speed,self.step)
                else:
                    _,curves,counts=payload; fig=self.figures['Monte Carlo'];fig.clear();axes=fig.subplots(3,1)
                    for ax,key in zip(axes,('error','accuracy','hypothesis')):
                        for name,y in curves.items():
                            if name.endswith(key):ax.plot(np.arange(1,len(y)+1),y,label=name)
                        ax.set_ylabel('Position error (%)' if key=='error' else key);ax.legend(fontsize=8)
                    self.canvases['Monte Carlo'].draw_idle(); self.status.set('Batch finished; counts vary after early goal termination.')
        except queue.Empty:pass
        self.root.after(70,self.poll)
    def draw_map(self,ax,title):
        ax.imshow(self.maze.wall_mask,cmap='Greys',vmin=0,vmax=1)
        ax.set_xticks(np.arange(self.maze.width));ax.set_yticks(np.arange(self.maze.height));ax.set_title(title)
        ax.set_xticks(np.arange(-.5,self.maze.width),minor=True);ax.set_yticks(np.arange(-.5,self.maze.height),minor=True);ax.grid(which='minor',alpha=.25)
    def click(self,event):
        if self.busy or event.inaxes is None or event.xdata is None:return
        r,c=int(round(event.ydata)),int(round(event.xdata));x=self.maze.index.get((r,c))
        if x is None:return
        mode=self.clickmode.get()
        if mode=='Explore sensor': self.sensor(x)
        else:
            self.locations[['Start A','Goal A','Start B','Goal B'].index(mode)]=(r,c)
            self.update_locations();self.reset()
    def sensor(self,x):
        try:eps=float(self.vars['Sensor ε'].get());O=build_sensor_vectors(self.maze,eps)
        except Exception:return
        fig=self.figures['Sensor Model Explorer'];fig.clear()
        # A dedicated description row keeps its text outside the table header,
        # even when the window is shorter than the original development screen.
        grid=fig.add_gridspec(3,1,height_ratios=[1,.18,1.8])
        ax=fig.add_subplot(grid[0]);self.draw_map(ax,'Click a free cell to inspect its sensor')
        r,c=self.maze.coords[x];ax.plot(c,r,'o',color='#0284c7')
        bits=self.maze.true_bits[x]
        info=fig.add_subplot(grid[1]);info.axis('off')
        info.text(.5,.5,f'Cell {(int(r),int(c))} | true N,E,W,S = '+''.join(map(str,bits)),
                  ha='center',va='center',fontsize=10,transform=info.transAxes)
        ax=fig.add_subplot(grid[2]);ax.axis('off')
        rows=[]
        for e in range(16):
            d=sum(int(a)!=int(b) for a,b in zip(f'{e:04b}',bits))
            rows.append([f'{e:04b}',d,f'(1−{eps:.3f})^{4-d} × {eps:.3f}^{d}',f'{O[e,x]:.8f}'])
        table=ax.table(cellText=rows,colLabels=['e','d','Likelihood formula','P(e|cell)'],
                       colWidths=[.12,.08,.55,.25],bbox=[0,0,1,1],cellLoc='center')
        table.auto_set_font_size(False);table.set_fontsize(8)
        self.canvases['Sensor Model Explorer'].draw_idle()
    def redraw(self):
        fig=self.figures['Live Run'];fig.clear()
        panels=fig.subplots(5,1,gridspec_kw={'height_ratios':[.22,1.3,.55,1,1]})
        legend_panel=panels[0];legend_panel.axis('off')
        axs=[panels[1],panels[3],panels[4]]
        summary=panels[2];summary.axis('off')
        self.draw_map(axs[0],f'Live run • t={self.t} • {self.scenario.get()}')
        colors=('#0284c7','#e87914')
        for j in range(2):
            route=shortest_path(self.maze,self.maze.index[tuple(self.locations[2*j])],self.maze.index[tuple(self.locations[2*j+1])])
            planned=self.maze.coords[route]
            axs[0].plot(planned[:,1],planned[:,0],':',color=colors[j],linewidth=2,alpha=.45,label='Planned '+('A','B')[j])
            for cell,marker in [(self.locations[2*j],'s'),(self.locations[2*j+1],'*')]:
                axs[0].scatter(cell[1],cell[0],marker=marker,s=110,color=colors[j],edgecolor='black',zorder=5)
        if self.data:
            d=self.data; truth=d['truth'];methods=d['methods']
            for j in range(2):
                if self.truthshow.get():axs[0].plot(truth[:,j,1],truth[:,j,0],'-o',color=colors[j],label='True '+('A','B')[j],markersize=3)
                axs[0].scatter(*truth[-1,j,::-1],s=110,color=colors[j],zorder=7)
                for name,m in methods.items():
                    if self.show[name].get():
                        p=m['positions'];drawn=cardinal_plot_path(p[:,j]);axs[0].plot(drawn[:,1],drawn[:,0],{'Filter':':','Smooth':'-.','Viterbi':'--'}[name],color=colors[j],marker='.',markersize=3,label=name+' '+('A','B')[j])
                        axs[0].scatter(*p[-1,j,::-1],marker='x',color=colors[j],s=80)

            handles,labels=axs[0].get_legend_handles_labels()
            legend_panel.legend(handles,labels,fontsize=7,ncol=4,loc='center')
            errors=[[name,f"{m['error'][-1,0]:.2f}%",f"{m['error'][-1,1]:.2f}%",
                     f"{m['error'][:,0].mean():.2f}%",f"{m['error'][:,1].mean():.2f}%",
                     'XY'[m['w'][-1]],self.boolean(m['w'][-1]==0),
                     self.boolean(m['w'][-1]==d['true_w'][-1])] for name,m in methods.items()]
            table=summary.table(cellText=errors,colLabels=['Method','Latest A (%)','Latest B (%)','Path mean A (%)','Path mean B (%)','Chosen W','X hypothesis','Correct?'],
                                cellLoc='center',bbox=[0,0,1,1])
            table.auto_set_font_size(False);table.set_fontsize(7)
            a,b,w=marginals(d['filters'][-1])
            for ax,p,name in zip(axs[1:],(a,b),('Slot A','Slot B')):
                self.draw_map(ax,name+' marginal (unlabelled posterior)')
                if self.heat.get():
                    grid=np.full((4,16),np.nan);grid[tuple(self.maze.coords.T)]=p
                    im=ax.imshow(grid,cmap='YlOrRd',vmin=0,vmax=max(a.max(),b.max()));fig.colorbar(im,ax=ax,shrink=.6)
            r=d['records'][-1];m=methods['Viterbi']
            msg=f"t={self.t} | e1={r['obs'][0]:04b}, e2={r['obs'][1]:04b}\nP(X)={w[0]:.4f}, P(Y)={w[1]:.4f} | alignment: {'swapped' if d['swap'] else 'direct'}\nViterbi error (%) A/B={m['error'][-1]} | accuracy={m['accuracy'][-1]}\nJumps F/S/V="+str({n:x['jumps'].tolist() for n,x in methods.items()})
            if self.god.get():msg+=f"\nTrue W={'XY'[r['w']]} | sources={r['sources']}"
            self.status.set(msg)
            self.draw_hypothesis();self.draw_metrics();self.fill_table();self.fill_live_table()
        else:
            summary.text(.5,.5,'Initial uncertainty: starts are unknown. Press New Run, then Step or Play.',ha='center',va='center',fontsize=9)
            self.draw_hypothesis()
            handles,labels=axs[0].get_legend_handles_labels()
            legend_panel.legend(handles,labels,fontsize=7,ncol=4,loc='center')
            n=self.maze.n
            for ax,name in zip(axs[1:],('Slot A','Slot B')):
                self.draw_map(ax,f'{name}: uniform initial probability 1/{n} on every free cell')
                grid=np.full((4,16),np.nan);grid[tuple(self.maze.coords.T)]=1/n
                im=ax.imshow(grid,cmap='YlOrRd',vmin=0,vmax=1/n);fig.colorbar(im,ax=ax,shrink=.6)
            for item in self.table.get_children():self.table.delete(item)
            self.fill_live_table()
        self.canvases['Live Run'].draw_idle()
    def draw_hypothesis(self):
        d=self.data;fig=self.figures['Hypothesis'];fig.clear();axs=fig.subplots(2,1)
        axs[0].set_ylim(-.05,1.05);axs[0].set_ylabel('Probability');axs[0].grid(alpha=.2)
        if not d:
            axs[0].plot([0],[.5],'o',label='P(W X) = 0.5',markersize=9)
            axs[0].plot([0],[.5],'x',label='P(W Y) = 0.5',markersize=9)
            axs[0].set_xlim(-.5,.5);axs[0].set_xticks([0]);axs[0].set_xlabel('t = 0 (prior)')
            axs[0].legend();axs[1].axis('off')
            axs[1].text(.5,.65,'No observations received yet.\nClick New Run, then Step or Play.',
                        ha='center',va='center',transform=axs[1].transAxes)
            axs[1].text(.5,.3,'X: reading 1 → A, reading 2 → B\nY: reading 1 → B, reading 2 → A',
                        ha='center',va='center',transform=axs[1].transAxes)
            self.canvases['Hypothesis'].draw_idle();return
        prob=d['methods']['Filter']['prob'];x=np.arange(1,self.t+1)
        # Markers remain visible for a one-observation run. Distinct dash styles
        # make coincident 0.5 curves visible instead of hiding one another.
        axs[0].plot(x,prob[:,0],'-o',label='P(W X)',markersize=5)
        axs[0].plot(x,prob[:,1],'--x',label='P(W Y)',markersize=5)
        axs[0].set_xlim(.5,max(1.5,self.t+.5));axs[0].legend()
        tied=np.allclose(prob,.5,atol=1e-12,rtol=0)
        axs[0].set_title('Both hypotheses have probability 0.5 (label symmetry)' if tied else 'Association hypothesis probabilities')
        rows=[m['w'] for m in d['methods'].values()];labels=list(d['methods'])
        if self.god.get():
            rows.insert(0,d['true_w']);labels.insert(0,'True W')
        axs[1].imshow(rows,aspect='auto',vmin=0,vmax=1,cmap='coolwarm',extent=(.5,self.t+.5,len(rows)-.5,-.5))
        axs[1].set_yticks(range(len(rows)),labels);axs[1].set_xlabel('t • blue=X: (1)→A,(2)→B; red=Y: (1)→B,(2)→A')
        if self.god.get():
            for i,row in enumerate(rows[1:],1):
                for t,w in enumerate(row):axs[1].text(t+1,i,'✓' if w==d['true_w'][t] else '×',ha='center',color='green' if w==d['true_w'][t] else 'black',fontsize=8)
        self.canvases['Hypothesis'].draw_idle()
    def draw_metrics(self):
        fig=self.figures['Metrics'];fig.clear();axs=fig.subplots(3,1)
        for ax,key in zip(axs,('error','accuracy','hypothesis')):
            for name,m in self.data['methods'].items():
                y=np.asarray(m[key]); x=np.arange(1,len(y)+1)
                if y.ndim==2:
                    ax.plot(x,y[:,0],alpha=.35,linewidth=.8,label=name+' A');ax.plot(x,y[:,1],alpha=.35,linewidth=.8,label=name+' B')
                # These curves are current revised paths; dotted curves below
                # preserve what was known at each prefix, especially Viterbi.
                ax.plot(x,y.mean(axis=1) if y.ndim==2 else y,label=name+' revised avg')
                ax.plot(np.arange(1,len(self.history)+1),[r[name][key] for r in self.history],':',label=name+' online prefix')
            ax.set_ylabel('Position error (%)' if key=='error' else key);ax.legend(fontsize=6,ncol=3);ax.grid(alpha=.2)
        axs[-1].set_xlabel('t');self.canvases['Metrics'].draw_idle()
    def comparison_rows(self):
        if not self.data:return []
        d=self.data;rows=[]
        for i,truth in enumerate(d['truth']):
            for name in ('Filter','Smooth','Viterbi'):
                m=d['methods'][name];w=int(m['w'][i])
                rows.append([i+1,name,*[self.cell(p) for p in truth],
                             *[self.cell(p) for p in m['positions'][i]],
                             *[round(float(e),3) for e in m['error'][i]],
                             'XY'[w],self.boolean(w==0),self.boolean(w==d['true_w'][i])])
        return rows

    def fill_live_table(self):
        table=getattr(self,'live_table',None)
        if table is None:return
        table.delete(*table.get_children())
        last=None
        for row in self.comparison_rows():
            last=table.insert('',tk.END,values=row,tags=('match' if row[-1]=='True' else 'miss',))
        if last is not None:table.see(last)

    def table_rows(self):
        if not self.data:return []
        d=self.data;ms=d['methods'];rows=[]
        for i,r in enumerate(d['records']):
            f,s,v=[ms[n] for n in ('Filter','Smooth','Viterbi')]
            a,b=d['truth'][i];va,vb=v['positions'][i]
            rows.append([i+1,self.cell(a),self.cell(b),f"{r['obs'][0]:04b}",f"{r['obs'][1]:04b}",
                         'XY'[r['w']],*['XY'[m['w'][i]] for m in (f,s,v)],
                         round(float(f['prob'][i,0]),6),
                         *[self.cell(p) for m in (f,s,v) for p in m['positions'][i]],
                         *[round(float(e),3) for m in (s,v) for e in m['error'][i]],
                         *[self.boolean(m['w'][i]==0) for m in (s,v)],
                         *[self.boolean(m['w'][i]==r['w']) for m in (s,v)],
                         self.boolean(np.array_equal(a,va)),self.boolean(np.array_equal(b,vb)),
                         self.boolean(v['w'][i]==r['w'])])
        return rows
    def fill_table(self):
        self.table.delete(*self.table.get_children())
        for row in self.table_rows():
            self.table.insert('',tk.END,values=row,tags=('match' if row[-3]=='True' and row[-2]=='True' else 'miss',))
    def export(self):
        if not self.data:return
        path=filedialog.asksaveasfilename(defaultextension='.csv')
        if path:
            with open(path,'w',newline='',encoding='utf-8') as f:
                writer=csv.writer(f);writer.writerow(self.columns);writer.writerows(self.table_rows())
            with open(path[:-4]+'_live_comparison.csv','w',newline='',encoding='utf-8') as f:
                writer=csv.writer(f);writer.writerow(self.comparison_columns);writer.writerows(self.comparison_rows())
            # Also export all numeric metrics, including online prefix scores.
            with open(path[:-4]+'_metrics.csv','w',newline='',encoding='utf-8') as f:
                w=csv.writer(f);w.writerow(['t','method','error A (%)','error B (%)','error avg (%)','path accuracy A','path accuracy B','path accuracy avg','hypothesis accuracy','online prefix error avg (%)','online prefix accuracy avg','online prefix hypothesis accuracy','global swap','path mean error A (%)','path mean error B (%)'])
                for i in range(self.t):
                    for name,m in self.data['methods'].items():
                        online=self.history[i][name]
                        w.writerow([i+1,name,*m['error'][i],m['error'][i].mean(),*m['accuracy'][i],m['accuracy'][i].mean(),m['hypothesis'][i],online['error'],online['accuracy'],online['hypothesis'],self.data['swap'],*m['error'][:i+1].mean(axis=0)])
    def png(self):
        name=self.book.tab(self.book.select(),'text')
        if name not in self.figures:name='Live Run'
        path=filedialog.asksaveasfilename(defaultextension='.png')
        if path:self.figures[name].savefig(path,dpi=160)
    def load(self):
        if self.busy:return
        path=filedialog.askopenfilename(filetypes=[('Maze text','*.txt'),('All','*')])
        if path:
            try:self.maze=validate_maze(Maze.from_file(path));self.random_scenario()
            except Exception as e:messagebox.showerror('Maze',str(e))
    def mc(self):
        if self.busy:return
        try:
            v,options,s,g,h=self.settings();maze=self.maze; token=self.generation
            self.progress['value']=0; self.playing=False
            def job():
                curves,counts=monte_carlo(maze,s,g,v['MC runs'],v['Max steps'],v['Motion ε'],v['Sensor ε'],v['Seed'],self.cancel,lambda a,b:self.events.put((token,'progress',100*a/b)),**options)
                return 'mc',curves,counts
            self.launch(job)
        except Exception as e:messagebox.showerror('Batch',str(e))

def main():
    root=tk.Tk();App(root);root.mainloop()
