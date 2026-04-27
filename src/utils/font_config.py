import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import platform
import os

def get_system_chinese_fonts():
    """
    获取系统中可用的中文字体列表
    """
    system = platform.system()
    
    font_candidates = []
    
    if system == 'Windows':
        font_candidates = [
            'SimHei',
            'Microsoft YaHei',
            'SimSun',
            'NSimSun',
            'FangSong',
            'KaiTi',
            'MingLiU',
            'PMingLiU',
            'Segoe UI Symbol',
        ]
    elif system == 'Darwin':
        font_candidates = [
            'PingFang SC',
            'Hiragino Sans GB',
            'Heiti SC',
            'STHeiti',
            'Arial Unicode MS',
        ]
    else:
        font_candidates = [
            'WenQuanYi Micro Hei',
            'WenQuanYi Zen Hei',
            'Noto Sans CJK SC',
            'Noto Serif CJK SC',
            'AR PL UKai CN',
            'AR PL UMing CN',
            'Droid Sans Fallback',
        ]
    
    available_fonts = []
    font_names = set([f.name for f in fm.fontManager.ttflist])
    
    for font in font_candidates:
        if font in font_names:
            available_fonts.append(font)
    
    available_fonts.append('Arial')
    available_fonts.append('DejaVu Sans')
    
    return available_fonts

def setup_chinese_font():
    """
    设置matplotlib支持中文显示
    """
    chinese_fonts = get_system_chinese_fonts()
    
    if len(chinese_fonts) > 0:
        plt.rcParams['font.sans-serif'] = chinese_fonts
        print(f"已设置中文字体: {chinese_fonts[0]}")
    else:
        print("警告: 未找到中文字体，中文可能显示为方框")
    
    plt.rcParams['axes.unicode_minus'] = False
    
    return chinese_fonts

def get_chinese_font_properties():
    """
    获取中文字体属性对象，用于需要显式设置字体
    """
    chinese_fonts = get_system_chinese_fonts()
    
    if len(chinese_fonts) > 0:
        return fm.FontProperties(family=chinese_fonts[0])
    else:
        return fm.FontProperties(family='sans-serif')

def test_chinese_display():
    """
    测试中文显示是否正常
    """
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.text(0.5, 0.7, '中文测试: 你好世界', fontsize=16, ha='center')
    ax.text(0.5, 0.3, 'English Test: Hello World', fontsize=16, ha='center')
    ax.set_title('字体测试', fontsize=14)
    ax.set_xlabel('X轴标签', fontsize=12)
    ax.set_ylabel('Y轴标签', fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    
    plt.tight_layout()
    
    test_path = './font_test.png'
    plt.savefig(test_path, dpi=100, bbox_inches='tight')
    print(f"字体测试图已保存到: {test_path}")
    plt.close()
    
    return test_path

def set_matplotlib_style():
    """
    设置统一的matplotlib样式，包含中文支持
    """
    setup_chinese_font()
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 150
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['savefig.facecolor'] = 'white'
    
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    
    plt.rcParams['axes.titleweight'] = 'bold'

if __name__ == "__main__":
    print("="*50)
    print("中文配置测试")
    print("="*50)
    
    fonts = get_system_chinese_fonts()
    print(f"\n系统可用中文字体: {fonts}")
    
    set_matplotlib_style()
    
    test_chinese_display()
    
    print("\n测试完成!")
