"""Show V9 sensitivity to prompt density, holding mini-batch size and evaluated rows fixed."""
import numpy as np
import pandas as pd
from figures import PUB, BLUE, TEAL, RED, INK, GREY, GRID, page, save, plt


def render():
    table=pd.read_csv(PUB/'v9_summary.csv',index_col='case').loc[['fixed_1','fixed_2','fixed_3','fixed_6']]
    fig=page(10,'沒有同題文章時，交叉確認能減少錯誤分群',
        '每批 29 或 30 篇，固定評估 2,699 篇。橫向比較每個題目能看到幾篇文章，縱軸比較各版與 V5 的差距。',
        '每種情境採用 5 種分批方式，先合併五折再算 BA。各批同題篇數為設計上限，少一篇的題目有一批例外。')
    ax=fig.add_axes([.111,.21,.80,.46])
    ax.axhline(0,c=INK,lw=1.2)
    ax.grid(axis='y',color=GRID)
    x=np.arange(4)
    for key,name,c,offset in [('V8','V8 雙分群',RED,-.25),('Word','V9 Word 詞彙',BLUE,0),
                              ('V9','V9 詞彙與字元',TEAL,.25)]:
        vals=table[key+'_vs_V5_pp'].values
        bars=ax.bar(x+offset,vals,.21,color=c,label=name)
        for b,d in zip(bars,vals):
            ax.annotate(f'{d:+.2f}',xy=(b.get_x()+b.get_width()/2,d),
                        xytext=(0,5 if d>=0 else -5),textcoords='offset points',
                        ha='center',va='bottom' if d>=0 else 'top',fontsize=10.5,weight='bold',color=c)
    ax.set_xticks(x,['每題 1 篇','每題 2 篇','每題 3 篇','每題 6 篇'])
    ax.set_ylim(-1.08,2.25)
    ax.tick_params(pad=6)
    ax.set_ylabel('相對 V5 的 BA 差（百分點）',labelpad=9)
    ax.legend(ncol=3,frameon=False,loc='lower left',bbox_to_anchor=(0,1.015),borderaxespad=0)
    a,b=table.iloc[0][['wrong_word','wrong_group']]*100
    fig.text(.11,.13,f'每題一篇時，V9 Word 有 {a:.2f}% 的文章進入混題群組。加入字元確認後降至 {b:.2f}%。',
             color=GREY,fontsize=11.5)
    save(fig,'10_v9')


if __name__=='__main__':
    render()
