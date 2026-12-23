"""Small Tk desktop UI: one map, one table, no inference work on the UI thread."""
import csv
import json
from dataclasses import asdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from core import Settings, Simulation, CSV_COLUMNS, cardinal_segments


def draw_map(ax, sim, view='Both', trails=True):
    ax.clear(); g=sim.grid
    ax.imshow(g.walls,cmap='Greys',vmin=0,vmax=1,origin='upper')
    ax.set(xlabel='Column',ylabel='Row')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if g.size <= 24:
        ax.set_xticks(np.arange(-.5,g.size),minor=True)
        ax.set_yticks(np.arange(-.5,g.size),minor=True)
        ax.grid(which='minor',alpha=.12)
        ax.tick_params(which='minor',bottom=False,left=False)
    ax.set_title(f'{sim.settings.agents} agents  |  {g.size} × {g.size} grid  |  '
                 f'{g.obstacle_percent:.1f}% obstacles  |  step {len(sim.records)}')
    colors = __import__('matplotlib').colormaps['tab20']
    truth = np.array([g.coords[sim.starts]]+[r['truth'] for r in sim.records])
    for a in range(sim.settings.agents):
        color=colors(a%20)
        if trails:
            ax.plot(truth[-80:,a,1],truth[-80:,a,0],color=color,lw=1.7,alpha=.7)
        ax.scatter(*truth[-1,a,::-1],s=36,color=color,zorder=4)
        if sim.settings.agents <= 30:
            ax.annotate(str(a+1),truth[-1,a,::-1],xytext=(4,4),textcoords='offset points',fontsize=8)
        for name,style,marker in [('PF','--','x'),('KF',':','+')]:
            if sim.records and view in ('Both',name):
                p=np.array([r['methods'][name]['positions'][a] for r in sim.records[-80:]])
                if trails:
                    q=cardinal_segments(p)
                    ax.plot(q[:,1],q[:,0],style,color=color,lw=1,alpha=.65)
                ax.scatter(*p[-1,::-1],marker=marker,color=color,s=75,zorder=5)
    r,c=g.coords[g.hub]
    ax.scatter(c,r,marker='*',s=150,facecolors='none',edgecolors='#475569',zorder=3)
    legend=[Line2D([0],[0],color='#475569',marker='o',label='Actual',lw=1.7)]
    for name,style,marker in [('PF','--','x'),('KF',':','+')]:
        if view in ('Both',name):
            legend.append(Line2D([0],[0],color='#475569',ls=style,marker=marker,label=name))
    ax.legend(handles=legend,loc='upper left',fontsize=8)


def hypothesis_rows(record):
    true_mapping=', '.join(f'r{j+1}→A{int(a)+1}' for j,a in enumerate(record['sources']))
    rows=[]
    for name,m in record['methods'].items():
        chosen=', '.join(f'r{int(j)+1}→A{a+1}' for a,j in enumerate(m['chosen']))
        rows.append((record['t'],name,chosen,str(bool(m['correct'].all())),
                     f"{int(m['correct'].sum())}/{len(m['correct'])}",true_mapping))
    return rows


def association_rows(record):
    rows=[]
    for a in range(len(record['truth'])):
        for name,m in record['methods'].items():
            j=int(m['chosen'][a])
            rows.append((record['t'],a+1,name,f'r{j+1}→A{a+1}',
                tuple(np.round(record['detections'][j],3)),
                f"A{int(record['sources'][j])+1}",str(bool(m['correct'][a])),
                tuple(record['truth'][a]),tuple(m['positions'][a]),
                f"{m['error'][a]:.2f}",tuple(record['commands'][a])))
    return rows


def draw_comparison(fig, records):
    fig.clear()
    axes=fig.subplots(2,1,sharex=True)
    for name,color in [('PF','#2563eb'),('KF','#e87914')]:
        if records:
            errors=np.array([r['methods'][name]['error'].mean() for r in records])
            hits=np.array([r['methods'][name]['hit'].mean() for r in records])
            t=np.arange(1,len(records)+1)
            axes[0].plot(t,np.cumsum(errors)/t,label=name,color=color,lw=2,marker='.' if len(t)<20 else None)
            axes[1].plot(t,100*np.cumsum(hits)/t,label=name,color=color,lw=2,marker='.' if len(t)<20 else None)
    axes[0].set_ylabel('Mean position error (%)')
    axes[0].set_title('PF vs KF • cumulative results over all agents and steps')
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel('Path accuracy (%)');axes[1].set_xlabel('Completed step')
    axes[1].set_ylim(0,105);axes[1].axhline(90,color='#64748b',ls='--',label='90% target')
    for ax in axes:
        ax.grid(alpha=.2)
        if records:ax.legend(loc='best')
    if not records:axes[0].text(.5,.5,'Press Step or Play to start',ha='center',transform=axes[0].transAxes)


class App:
    def __init__(self, root):
        self.root=root;root.title('Lab 5 • Controls, hypotheses and live data')
        root.geometry('1180x780');root.minsize(850,620)
        self.executor=ThreadPoolExecutor(max_workers=1)
        self.future=None;self.sim=None;self.playing=False;self.closed=False
        self.live_window=None;self.live_canvas=None;self.drawn_steps=0
        self.play_after=None
        style=ttk.Style();style.theme_use('clam');style.configure('TButton',padding=5)
        settings=ttk.Frame(root,padding=(12,8));settings.pack(fill='x')
        self.vars={};defaults=asdict(Settings())
        fields=[('Agents','agents'),('Grid side','size'),('Obstacles %','obstacles'),
                ('Particles / agent','particles'),('Steps','steps'),('Seed','seed')]
        for i,(label,key) in enumerate(fields):
            row,col=divmod(i,3)
            frame=ttk.Frame(settings);frame.grid(row=row,column=col,padx=6,pady=3,sticky='ew')
            ttk.Label(frame,text=label).pack(side='left')
            self.vars[key]=tk.StringVar(value=str(defaults[key]))
            ttk.Entry(frame,textvariable=self.vars[key],width=9).pack(side='right',padx=6)
            settings.columnconfigure(col,weight=1)
        sliders=ttk.Frame(root,padding=(18,0));sliders.pack(fill='x')
        for key,label,lo,hi in [('sensor','Sensor noise σ (cells)',.01,3.),
                                ('motion','Motion noise probability',0.,.8)]:
            frame=ttk.Frame(sliders);frame.pack(side='left',fill='x',expand=True,padx=(0,16))
            ttk.Label(frame,text=label).pack(side='left')
            self.vars[key]=tk.StringVar(value=str(defaults[key]))
            ttk.Entry(frame,textvariable=self.vars[key],width=6).pack(side='right')
            tk.Scale(frame,from_=lo,to=hi,resolution=.01,orient='horizontal',
                     variable=self.vars[key],showvalue=False,highlightthickness=0,
                     length=190).pack(side='left',fill='x',expand=True,padx=8)
        ttk.Label(root,text='Noise and settings apply on New / Reset. Play opens a separate large animation window.',
                  padding=(18,4)).pack(anchor='w')
        controls=ttk.Frame(root,padding=(12,0));controls.pack(fill='x')
        for text,callback in [('New / Reset',self.new),('Step',self.step),
                              ('Play / Pause',self.play),('Open live window',self.open_live),
                              ('Export CSV',self.export)]:
            ttk.Button(controls,text=text,command=callback).pack(side='left',padx=3)
        self.view=tk.StringVar(value='Both');self.trails=tk.BooleanVar(value=True)
        self.summary=tk.StringVar(value='Building map…')
        ttk.Label(root,textvariable=self.summary,font=('Segoe UI',10,'bold'),
                  padding=(16,8)).pack(fill='x')
        selector=ttk.Frame(root,padding=(16,0));selector.pack(fill='x')
        ttk.Label(selector,text='Inspect step:').pack(side='left')
        self.selected_step=tk.StringVar(value='0')
        self.step_picker=ttk.Combobox(selector,textvariable=self.selected_step,
                                     values=['0'],state='readonly',width=8)
        self.step_picker.pack(side='left',padx=6)
        self.step_picker.bind('<<ComboboxSelected>>',self.select_step)
        self.follow=tk.BooleanVar(value=True)
        ttk.Checkbutton(selector,text='Follow latest step',variable=self.follow,
                        command=self.refresh_tables).pack(side='left')
        ttk.Label(selector,text='Double-click a hypothesis to inspect its readings.').pack(side='left',padx=14)
        self.book=ttk.Notebook(root);self.book.pack(fill='both',expand=True,padx=12,pady=8)
        self.data_frame=ttk.Frame(self.book);self.book.add(self.data_frame,text='Live data association')
        self.table=self.make_table(self.data_frame,(
            'Step','Agent','Method','Chosen association','Observed (row, col)',
            'True source','Correct?','Actual position','Estimated position','Error (%)','Command'))
        history=ttk.Frame(self.book);self.book.add(history,text='Hypotheses • every step')
        ttk.Label(history,text='For N agents the hypothesis is a complete reading-to-agent assignment. '
                  'Whole hypothesis = True only when every assignment is correct.',
                  wraplength=1050,padding=6).pack(anchor='w')
        self.hypotheses=self.make_table(history,(
            'Step','Method','Chosen hypothesis','Whole hypothesis correct?','Correct assignments','True hypothesis'))
        self.hypotheses.column('Chosen hypothesis',width=450,stretch=False)
        self.hypotheses.column('True hypothesis',width=450,stretch=False)
        self.hypotheses.column('Whole hypothesis correct?',width=190,stretch=False)
        self.hypotheses.bind('<Double-1>',self.inspect_hypothesis)
        graph_frame=ttk.Frame(self.book);self.book.add(graph_frame,text='PF vs KF graphs')
        ttk.Label(graph_frame,text='Both curves are cumulative averages. Lower error is better; higher accuracy is better.',
                  padding=6).pack(anchor='w')
        self.graph_fig=Figure(figsize=(9,5),dpi=100,layout='constrained')
        self.graph_canvas=FigureCanvasTkAgg(self.graph_fig,graph_frame)
        self.graph_canvas.get_tk_widget().pack(fill='both',expand=True)
        draw_comparison(self.graph_fig,[])
        self.status=tk.StringVar(value='')
        label=ttk.Label(root,textvariable=self.status,wraplength=1100,padding=(16,4))
        label.pack(fill='x')
        root.bind('<Configure>',lambda e:label.configure(wraplength=max(500,e.width-40))
                  if e.widget==root else None)
        self.root.protocol('WM_DELETE_WINDOW',self.close)
        self.root.after(60,self.poll);self.new()

    @staticmethod
    def make_table(parent,columns):
        holder=ttk.Frame(parent);holder.pack(fill='both',expand=True)
        table=ttk.Treeview(holder,columns=columns,show='headings')
        for c in columns:
            table.heading(c,text=c)
            table.column(c,width=140 if 'position' in c or 'Observed' in c else 110,stretch=False)
        for c in ('Step','Agent','Method'):
            if c in columns:table.column(c,width=65,stretch=False)
        sy=ttk.Scrollbar(holder,orient='vertical',command=table.yview);sy.pack(side='right',fill='y')
        sx=ttk.Scrollbar(holder,orient='horizontal',command=table.xview);sx.pack(side='bottom',fill='x')
        table.configure(yscrollcommand=sy.set,xscrollcommand=sx.set);table.pack(fill='both',expand=True)
        table.tag_configure('correct',background='#e0f3e6')
        table.tag_configure('wrong',background='#ffe4e4')
        return table

    def settings(self):
        values={k:v.get() for k,v in self.vars.items()}
        for k in ('agents','size','particles','steps','seed'):values[k]=int(values[k])
        for k in ('obstacles','sensor','motion'):values[k]=float(values[k])
        return Settings(**values).validate()

    def stop_playback(self):
        self.playing=False
        if self.play_after is not None:
            self.root.after_cancel(self.play_after);self.play_after=None

    def new(self):
        if self.future is not None:return
        try:settings=self.settings()
        except ValueError as e:messagebox.showerror('Settings',str(e));return
        self.stop_playback();self.summary.set('Building connected map and trackers…')
        self.future=self.executor.submit(lambda:('new',Simulation(settings)))

    def step(self):
        if self.future is not None or self.sim is None:return
        if len(self.sim.records)>=self.sim.settings.steps:
            self.stop_playback();return
        self.future=self.executor.submit(lambda:('step',self.sim.step()))
        self.status.set('Calculating both filters…')

    def advance_playback(self):
        self.play_after=None
        if self.playing:self.step()

    def play(self):
        if self.playing:
            self.stop_playback();return
        self.open_live()
        self.playing=True;self.step()

    def open_live(self):
        if self.live_window is not None and self.live_window.winfo_exists():
            self.live_window.deiconify();self.live_window.lift();return
        window=self.live_window=tk.Toplevel(self.root)
        window.title('Lab 5 • Large live run');window.geometry('1280x900')
        window.minsize(700,500)
        try:window.state('zoomed')
        except tk.TclError:
            try:window.attributes('-zoomed',True)
            except tk.TclError:pass
        controls=ttk.Frame(window,padding=8);controls.pack(fill='x')
        for text,callback in [('Play / Pause',self.play),('Step',self.step),
                              ('Data / hypotheses',self.show_data)]:
            ttk.Button(controls,text=text,command=callback).pack(side='left',padx=3)
        ttk.Label(controls,text='  Show:').pack(side='left')
        combo=ttk.Combobox(controls,textvariable=self.view,
                           values=['Both','PF','KF','Actual only'],state='readonly',width=12)
        combo.pack(side='left');combo.bind('<<ComboboxSelected>>',lambda _:self.redraw_live())
        ttk.Checkbutton(controls,text='Paths',variable=self.trails,
                        command=self.redraw_live).pack(side='left',padx=8)
        ttk.Button(controls,text='Fullscreen (F11)',command=self.toggle_fullscreen).pack(side='right')
        window.bind('<F11>',lambda _:self.toggle_fullscreen())
        window.bind('<Escape>',lambda _:window.attributes('-fullscreen',False))
        ttk.Label(window,textvariable=self.summary,padding=(12,4),font=('Segoe UI',10,'bold')).pack(fill='x')
        ttk.Label(window,text='Actual: circles  |  PF: ×  |  KF: +  |  '
                  'Full step-by-step assignments: Data / hypotheses',padding=(12,2)).pack(side='bottom',fill='x')
        self.live_fig=Figure(figsize=(10,9),dpi=100,layout='constrained')
        self.live_ax=self.live_fig.add_subplot(111)
        self.live_canvas=FigureCanvasTkAgg(self.live_fig,window)
        self.live_canvas.get_tk_widget().pack(fill='both',expand=True)
        window.protocol('WM_DELETE_WINDOW',self.close_live)
        self.redraw_live()

    def toggle_fullscreen(self):
        if self.live_window is not None:
            self.live_window.attributes('-fullscreen',not self.live_window.attributes('-fullscreen'))

    def show_data(self):
        self.root.deiconify();self.root.lift()

    def close_live(self):
        self.stop_playback()
        if self.live_window is not None:self.live_window.destroy()
        self.live_window=None;self.live_canvas=None

    def poll(self):
        if self.closed:return
        if self.future is not None and self.future.done():
            future=self.future;self.future=None
            try:
                kind,value=future.result()
                if kind=='new':
                    self.sim=value;self.drawn_steps=0
                    self.hypotheses.delete(*self.hypotheses.get_children())
                    self.follow.set(True)
                if len(self.sim.records)>=self.sim.settings.steps:self.stop_playback()
                self.redraw()
                if self.playing and self.play_after is None:
                    self.play_after=self.root.after(150,self.advance_playback)
            except Exception as e:
                self.stop_playback();self.status.set('Stopped due to an error.')
                messagebox.showerror('Simulation',str(e))
        self.root.after(60,self.poll)

    def select_step(self,event=None):
        self.follow.set(False);self.refresh_tables()

    def inspect_hypothesis(self,event=None):
        selected=self.hypotheses.selection()
        if selected:
            row=self.hypotheses.item(selected[0],'values')
            self.selected_step.set(str(row[0]));self.follow.set(False)
            self.book.select(self.data_frame);self.refresh_tables()

    def refresh_tables(self):
        if self.sim is None or self.future is not None:return
        records=self.sim.records
        self.table.delete(*self.table.get_children())
        if not records:
            self.selected_step.set('0');self.step_picker.configure(values=['0']);return
        if self.follow.get():self.selected_step.set(str(len(records)))
        index=max(0,min(len(records)-1,int(self.selected_step.get())-1))
        for row in association_rows(records[index]):
            self.table.insert('',tk.END,values=row,tags=('correct' if row[6]=='True' else 'wrong',))

    def redraw_live(self):
        if self.live_canvas is None or self.sim is None or self.future is not None:return
        draw_map(self.live_ax,self.sim,self.view.get(),self.trails.get())
        self.live_canvas.draw_idle()

    def redraw(self):
        if self.sim is None or self.future is not None:return
        sim=self.sim
        if hasattr(self,'graph_fig'):
            draw_comparison(self.graph_fig,sim.records)
            self.graph_canvas.draw_idle()
        if len(sim.records)!=self.drawn_steps:
            last=None
            for record in sim.records[self.drawn_steps:]:
                for row in hypothesis_rows(record):
                    last=self.hypotheses.insert('',tk.END,values=row,
                             tags=('correct' if row[3]=='True' else 'wrong',))
            self.drawn_steps=len(sim.records)
            self.step_picker.configure(values=[str(i) for i in range(1,len(sim.records)+1)])
            if self.follow.get() and last is not None:self.hypotheses.see(last)
        self.refresh_tables();self.redraw_live()
        if not sim.records:
            self.summary.set('Ready • press Play to open the large live run')
            self.status.set('Known starts and nominal commands; anonymous noisy readings. '
                            'Use New / Reset after changing sliders or settings.')
            return
        parts=[]
        for name,s in sim.summary().items():
            parts.append(f"{name}: path accuracy {s['accuracy']:.1f}% | mean error {s['error']:.2f}% | "
                         f"association {s['association']:.1f}% | {'PASS' if s['accuracy']>=90 else 'BELOW 90%'}")
        self.summary.set('\n'.join(parts))
        r=sim.records[-1]
        self.status.set(f"Step {r['t']}/{sim.settings.steps} • active sensor σ={sim.settings.sensor:.2f} cells • "
                        f"active motion noise={sim.settings.motion:.2f} • "
                        f"{sim.settings.agents*sim.settings.particles:,} particles • "
                        f"PF {r['methods']['PF']['ms']:.1f} ms / KF {r['methods']['KF']['ms']:.1f} ms. "
                        'Error (%) = normalized Manhattan position distance. '
                        'Green/red rows mean correct/incorrect association, not position accuracy.')

    def export(self):
        if self.future is not None or self.sim is None or not self.sim.records:return
        path=filedialog.asksaveasfilename(defaultextension='.csv',initialfile='lab5_live_data.csv')
        if not path:return
        try:
            with open(path,'w',newline='',encoding='utf-8') as f:
                w=csv.writer(f);w.writerow(CSV_COLUMNS);w.writerows(self.sim.rows())
            hypothesis_path=Path(path).with_name(Path(path).stem+'_hypotheses.csv')
            with hypothesis_path.open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.writer(f)
                w.writerow(['step','method','chosen hypothesis','whole hypothesis correct',
                            'correct assignments','true hypothesis'])
                for r in self.sim.records:w.writerows(hypothesis_rows(r))
            metadata=dict(settings=asdict(self.sim.settings),summary=self.sim.summary(),
                          steps_completed=len(self.sim.records),
                          actual_obstacle_percent=self.sim.grid.obstacle_percent,
                          walls=self.sim.grid.walls.astype(int).tolist(),
                          initial_positions=self.sim.grid.coords[self.sim.starts].tolist())
            Path(path).with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
            self.status.set('Saved all-step data CSV, hypotheses CSV, and settings JSON.')
        except OSError as e:messagebox.showerror('Export',str(e))

    def close(self):
        self.closed=True;self.stop_playback()
        self.executor.shutdown(wait=False,cancel_futures=True)
        self.root.destroy()


def main():
    root=tk.Tk();App(root);root.mainloop()
