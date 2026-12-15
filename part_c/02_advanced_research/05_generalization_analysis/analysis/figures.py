"""Render the report charts from aggregate tables. Also export slide-sized SVG."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt, ticker, colors
from matplotlib.lines import Line2D
from inputs import HERE, PUB, PRIV

OUT=HERE/'figures'
BLUE='#2155B6'
TEAL='#038574'
RED='#C04D2B'
GOLD='#B67B12'
PURPLE='#7152AE'
INK='#142D49'
GREY='#53677F'
GRID='#DBE4EE'
FONTS={f.name for f in font_manager.fontManager.ttflist}
TC=next((k for k in ['PingFang TC','Noto Sans CJK TC','Microsoft JhengHei','Heiti TC','Arial Unicode MS'] if k in FONTS),None)
if not TC:
    raise RuntimeError('Install a Traditional Chinese font, e.g. Noto Sans CJK TC')
plt.rcParams.update({'font.family':['DejaVu Sans',TC],'text.color':INK,'axes.labelcolor':GREY,
    'font.size':12,'xtick.color':GREY,'ytick.color':GREY,'figure.facecolor':'white',
    'xtick.major.size':0,'ytick.major.size':0,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,
    'svg.fonttype':'path','svg.hashsalt':'G10','axes.unicode_minus':False})
curves=pd.read_csv(PUB/'curves_complete.csv')
x=np.array([12,24,48,72,96,120])
ticks=[f'{n}' for n in x]


def curve(name,metric='valid'):
    return curves[curves.model==name].sort_values('prompts')[metric].to_numpy()*100


def page(i,heading,subtitle,foot):
    fig=plt.figure(figsize=(12.8,7.2))
    fig.text(.057,.943,f'PART C    /    NAME THAT LLM                                      {i:02d}    /    10',
             color=BLUE,weight='bold',fontsize=10,va='center')
    fig.text(.055,.856,heading,fontsize=23,weight='bold')
    fig.text(.057,.798,subtitle,fontsize=12.8,color=GREY)
    fig.add_artist(Line2D([.056,.948],[.092,.092],transform=fig.transFigure,color=GRID))
    fig.text(.057,.043,foot,color=GREY,fontsize=10.5)
    return fig


def save(fig,file):
    OUT.mkdir(exist_ok=True)
    view=PRIV/'preview'
    view.mkdir(exist_ok=True)
    fig.savefig(view/(file+'.png'),dpi=73)
    fig.savefig(OUT/(file+'.png'),dpi=300)
    fig.savefig(OUT/(file+'.svg'),metadata={'Date':None})
    plt.close(fig)


def axes(fig,lo,hi,ylabel='Balanced Accuracy（%）',width=.81):
    ax=fig.add_axes([.115,.217,width,.505])
    ax.grid(axis='y',color=GRID,lw=.9)
    ax.set_ylim(lo,hi)
    ax.set_xlim(8,124)
    ax.set_xticks(x,ticks)
    ax.tick_params(pad=8)
    ax.set_ylabel(ylabel,labelpad=11)
    ax.set_xlabel('每折訓練題數（最多 120 題）',labelpad=10)
    return ax


def line(ax,key,tag,c,metric='valid',offset=0,marker='o'):
    y=curve(key,metric)
    ax.plot(x,y,color=c,lw=2.6,marker=marker,ms=7,mec='white',mew=1)
    ax.text(125,y[-1]+offset,f'{tag}   {y[-1]:.1f}',color=c,weight='bold',va='center',fontsize=11.5)


def curves_figures():
    fig=page(1,'增加訓練題目仍有幫助，最後一段增幅縮小',
        '固定 30 題驗證，逐篇使用 RoBERTa、122 項文體與 Qwen 1.5B 六項統計（Rq）。',
        '每折依題目巢狀抽樣，先平均 3 個種子再平均 5 折。陰影為折間 ±1 SD，100% 訓練集只計算一次。')
    ax=axes(fig,22,46)
    y=curve('Rq')
    sd=curve('Rq','sd_folds')
    ax.fill_between(x,y-sd,y+sd,color=BLUE,alpha=.12,lw=0)
    ax.plot(x,y,lw=3,color=BLUE,marker='o',ms=8,mec='white',mew=1)
    for i,(a,b) in enumerate(zip(x,y)):
        ax.text(a,b+sd[i]+.7,f'{b:.2f}%',ha='center',fontsize=12,color=BLUE,weight='bold')
    ax.text(119,27,f'96 至 120 題增加 {y[-1]-y[-2]:.2f} 個百分點',ha='right',color=TEAL,fontsize=13)
    save(fig,'01_learning')
    fig=page(2,'訓練分數下滑，未見題目的分數上升',
        'Rq 的訓練與驗證差距由 64.95 縮小至 25.06 個百分點，仍有泛化落差。',
        '使用相同的 5 個外層驗證集，每個訓練子集分別估計標準化參數與分類器。')
    ax=axes(fig,15,100,width=.685)
    line(ax,'Rq','訓練',RED,'train')
    line(ax,'Rq','驗證',BLUE)
    ax.fill_between(x,curve('Rq'),curve('Rq','train'),color=GREY,alpha=.06)
    save(fig,'02_train_valid')
    fig=page(3,'文體與語意搭配，少量訓練資料也有優勢',
        '代表性逐篇分類器的驗證 BA。橫軸使用相同的訓練題目，各模型皆使用 Logistic Regression。',
        'RoBERTa 與 Qwen 均凍結。文體代表 122 項原始特徵，TF-IDF 使用單詞及連續兩詞。')
    ax=axes(fig,6,45,width=.60)
    for key,tag,c,m in [('E06','RoBERTa ＋ 文體',BLUE,'o'),('E04','TF-IDF ＋ 文體',TEAL,'s'),
        ('E03','文體',PURPLE,'^'),('E01','TF-IDF',RED,'D'),('E07','Qwen 1.5B 六項',GREY,'v')]:
        line(ax,key,tag,c,offset=1 if key=='E06' else 0,marker=m)
    save(fig,'03_models')
    fig=page(4,'TF-IDF 的訓練與驗證差距最大',
        '使用 120 題訓練時，純 TF-IDF 在訓練集達 100%，在未見題目僅 27.75%。',
        '差距以訓練 BA 減去驗證 BA。單看差距大小無法判斷模型優劣，欠擬合也可能出現小差距。')
    ax=axes(fig,0,90,'泛化差距（百分點）',width=.60)
    for key,tag,c,m in [('E01','TF-IDF',RED,'D'),('E04','TF-IDF ＋ 文體',TEAL,'s'),
        ('E06','RoBERTa ＋ 文體',BLUE,'o'),('E03','文體',PURPLE,'^')]:
        line(ax,key,tag,c,'gap',marker=m)
    save(fig,'04_gap')


def effects():
    fig=page(5,'機率特徵受題目影響，破折號更能區分模型',
        '各特徵總變異中，題目平均差異與模型平均差異分別占多少？',
        '只使用 149 個完整題組。殘差混合交互作用與個別文章差異，每格僅一篇，無法將兩者分開。')
    e=pd.read_csv(PUB/'effects.csv',index_col=0)
    keys=['non_ascii_letter_rate','q7_entropy','q15_entropy','q15_nll','has_sq_straight','p_emdash','has_emdash']
    names=['非 ASCII 字母比率','7B 平均熵','1.5B 平均熵','1.5B 平均 NLL','含直單引號','破折號頻率','含破折號']
    ax=fig.add_axes([.234,.182,.69,.51])
    ax.set_xlim(0,100)
    ax.set_ylim(-.65,len(keys)-.35)
    ax.set_yticks(range(len(keys)),names)
    ax.set_xticks(range(0,101,20),[f'{a}%' for a in range(0,101,20)])
    ax.tick_params(pad=7)
    ax.invert_yaxis()
    left=np.zeros(len(keys))
    for col,c,name in [('eta_prompt',BLUE,'題目'),('eta_model',TEAL,'模型'),('eta_residual','#E4EAF1','殘差')]:
        values=e.loc[keys,col].to_numpy()*100
        ax.barh(range(len(keys)),values,height=.69,left=left,color=c,label=name)
        for i,v in enumerate(values):
            if v>=8 and col!='eta_residual':
                ax.text(left[i]+v/2,i,f'{v:.1f}',color='white',fontsize=10,weight='bold',va='center',ha='center')
        left+=values
    ax.legend(ncol=3,loc='lower left',bbox_to_anchor=(0,1.002),frameon=False,borderaxespad=0)
    save(fig,'05_effects')


def batches():
    fig=page(6,'同樣的文章，能參照的同題文章變少就更難判斷',
        'V8 固定評估相同抽樣列。每題 5 篇時，只用抽樣批次重新推論，BA 下降 10.58 個百分點。',
        '本地 5 折，每種抽樣各 5 個種子。完整題組通常有 18 篇。本實驗用來測試敏感性，無法推知隱藏測試集組成。')
    s=pd.read_csv(PUB/'stress_summary.csv',index_col=0).loc[['full','uneven','mixed','sparse']]
    ax=fig.add_axes([.119,.196,.795,.477])
    ax.set_ylabel('Balanced Accuracy（%）',labelpad=10)
    ax.set_ylim(48,68)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(4))
    ax.grid(axis='y',color=GRID)
    for key,c,label,m,offset in [('V8_fixed_subset',BLUE,'從完整題組預測取出相同列','o',1),
                                  ('V8',RED,'僅用抽樣後的文章重新推論','s',-1.55)]:
        y=s[key].to_numpy()*100
        ax.scatter(range(4),y,color=c,s=88,label=label,marker=m,zorder=4)
        for j,v in enumerate(y):
            if j==0 and key=='V8':
                continue
            ax.text(j,v+offset,f'{v:.2f}%',color=c,fontsize=12,weight='bold',ha='center')
    ax.vlines(np.arange(4),s.V8*100,s.V8_fixed_subset*100,color='#BAC7D8',lw=3)
    ax.set_xticks(range(4),['完整題組','類別不均','每題篇數隨機','每題 5 篇'])
    ax.tick_params(pad=9)
    ax.set_xlim(-.45,3.45)
    ax.legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(0,1.02),borderaxespad=0)
    save(fig,'06_context')


def confusion():
    fig=page(7,'V8 的錯誤集中在相近版本，也有跨家族混淆',
        '橫軸為預測，縱軸為真實模型。每列合計 100%，僅標出對角線與占比達 10% 的格子。',
        '五折合併共 2,699 篇。Gemini 3.7 與 3.8 Flash 雙向混淆 89 篇，GLM 5.3 與 Flash 混淆 55 篇。')
    data=pd.read_csv(PUB/'confusion_V8_recall.csv',index_col=0)
    labels=['C-F5','C-O46','C-O48','C-O5','C-S5','G-31','G-36','G-37','G-38','P-55','P-L','P-S','P-T','P-6','GLM','GLM-F','Kimi','Qwen']
    long=['Claude Fable 5','Opus 4.6','Opus 4.8','Opus 5','Sonnet 5','Gemini 3.1 Pro','3.6 Flash','3.7 Flash','3.8 Flash','GPT 5.5','5.6 Luna','5.6 Sol','5.6 Terra','6 Astra','GLM 5.3','5.3 Flash','Kimi K3','Qwen 3.8']
    ax=fig.add_axes([.193,.178,.69,.573])
    vals=data.to_numpy()*100
    cm=colors.LinearSegmentedColormap.from_list('g10',['#F2F6FB','#9ABDEC','#275EAD','#123C7D'])
    img=ax.imshow(vals,vmin=0,vmax=100,aspect='auto',cmap=cm)
    for i,j in np.ndindex(vals.shape):
        v=vals[i,j]
        if v>=10 or i==j:
            ax.text(j,i,f'{v:.0f}',fontsize=9,weight='bold' if i==j else 'normal',va='center',ha='center',
                    color='white' if v>=58 else INK)
    for b in [4.5,8.5,13.5,15.5,16.5]:
        ax.axhline(b,color='white',lw=1.6)
        ax.axvline(b,color='white',lw=1.6)
    ax.set_xticks(range(18),labels,fontsize=8.1)
    ax.set_yticks(range(18),long,fontsize=9.1)
    ax.tick_params(pad=6)
    fig.colorbar(img,cax=fig.add_axes([.901,.179,.012,.57]),format=ticker.PercentFormatter(100))
    save(fig,'07_confusion')


def forest():
    fig=page(8,'加入文體特徵有幫助，增加模型規模的效果不明確',
        '逐篇分類的配對 BA 差值，單位為百分點。每條線為按題目重抽 2,000 次的 95% 區間。',
        '區間以既有折外預測為條件，未涵蓋重新訓練和多重比較。點落在零右側代表候選的觀察值較高。')
    ci=pd.read_csv(PUB/'paired.csv').set_index(['base','candidate'])
    cases=[('E05','E06','RoBERTa 加入文體'),('S3','Rq','S3 換成 Rq'),('E02','E03','文體從 94 項擴至 122 項'),
        ('E06','Rq','RoBERTa 與文體加入 1.5B'),('Rq','Nested','Rq 換成內層融合'),
        ('Rq','Rq7','Rq 加入 7B'),('Rq','E14','Rq 加入 37 項新特徵')]
    ax=fig.add_axes([.317,.18,.58,.54])
    ax.axvline(0,color=INK,lw=1.3)
    ax.set_xlim(-2.3,10.4)
    ax.grid(axis='x',color=GRID)
    ax.set_yticks(range(len(cases)),[r[2] for r in cases])
    ax.tick_params(pad=10)
    ax.set_ylim(len(cases)-.35,-.65)
    for i,(a,b,_) in enumerate(cases):
        d,lo,hi=ci.loc[(a,b),['oof_delta','lower','upper']].to_numpy(float)*100
        color=TEAL if lo>0 else GREY
        ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt='o',color=color,lw=2.5,capsize=5,ms=8)
        ax.text(hi+.32,i,f'{d:+.2f}',va='center',fontsize=12,color=color,weight='bold')
    save(fig,'08_paired')


def budget():
    fig=page(9,'同樣 1,080 篇，保留完整題組的觀察分數較高',
        '每個模型各有 60 篇訓練文章。每折固定 30 個未見題目，兩種抽樣方式各重複 3 次。',
        '兩種設計同時改變題目多樣性與每題的類別覆蓋，無法單獨估計題目數量的因果效果。')
    d=pd.read_csv(PUB/'split_summary.csv')
    ax=fig.add_axes([.12,.19,.8,.48])
    ids=['E03','E10','E12','E06']
    for key,off,c,label in [('120x9',-.17,BLUE,'120 題，每題 9 篇'),('60x18',.17,TEAL,'60 題，每題 18 篇')]:
        y=d[d.split==key].set_index('model').loc[ids,'mean'].to_numpy()*100
        bars=ax.bar(np.arange(4)+off,y,width=.31,color=c,label=label)
        ax.bar_label(bars,fmt='%.2f',padding=5,color=c,weight='bold')
    ax.set_ylim(0,43)
    ax.set_ylabel('Balanced Accuracy（%）',labelpad=11)
    ax.grid(axis='y',color=GRID)
    ax.set_xticks(range(4),['文體','文體 ＋ 1.5B','文體 ＋ 1.5B ＋ 7B','文體 ＋ RoBERTa'])
    ax.tick_params(pad=8)
    ax.legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(0,1.02),borderaxespad=0)
    save(fig,'09_budget')


if __name__=='__main__':
    curves_figures()
    effects()
    batches()
    confusion()
    forest()
    budget()
