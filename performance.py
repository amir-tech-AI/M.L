# performance.py
import csv
import os
import logging
import numpy as np
import pandas as pd
from datetime import datetime

# تنظیم logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def print_performance(summary):
    """
    نمایش خلاصه عملکرد با فرمت بهبود یافته و validation
    سازگار با هر دو فرمت: dict و main.py style
    
    Args:
        summary (dict): دیکشنری حاوی معیارهای عملکرد
    """
    try:
        # پشتیبانی از فرمت main.py (DataFrame row)
        if hasattr(summary, 'to_dict'):
            summary = summary.to_dict()
        elif hasattr(summary, 'iloc'):
            summary = summary.iloc[0].to_dict() if len(summary) > 0 else {}
        
        # Validation ورودی
        if not isinstance(summary, dict):
            logger.error("Summary must be a dictionary")
            raise ValueError("Invalid summary format")
        
        if not summary:
            logger.warning("Empty summary provided")
            print("No performance data available")
            return
        
        # mapping برای سازگاری با main.py
        field_mapping = {
            'Total Trades': 'total_trades',
            'Win Rate (%)': 'win_rate', 
            'Average Win (%)': 'avg_win',
            'Average Loss (%)': 'avg_loss',
            'Max Drawdown (%)': 'max_drawdown',
            'Final Capital ($)': 'final_capital',
            'Sharpe Ratio': 'sharpe_ratio',
            'Sortino Ratio': 'sortino_ratio',
            'Profit Factor': 'profit_factor',
            'Expectancy (%)': 'expectancy'
        }
        
        # تبدیل کلیدهای main.py به فرمت استاندارد
        normalized_summary = {}
        for old_key, new_key in field_mapping.items():
            if old_key in summary:
                normalized_summary[new_key] = summary[old_key]
            elif new_key in summary:
                normalized_summary[new_key] = summary[new_key]
        
        # اضافه کردن سایر کلیدها
        for key, value in summary.items():
            if key not in field_mapping and key not in field_mapping.values():
                normalized_summary[key] = value
        
        summary = normalized_summary
        # نمایش فرمت شده
        print("\n" + "="*50)
        print("        📊 PERFORMANCE SUMMARY 📊")
        print("="*50)
        
        # معیارهای اصلی با formatting بهتر
        metrics = [
            ('Total Trades', 'total_trades', ''),
            ('Win Rate', 'win_rate', '%'),
            ('Average Win', 'avg_win', '%'),
            ('Average Loss', 'avg_loss', '%'),
            ('Max Drawdown', 'max_drawdown', '%'),
            ('Final Capital', 'final_capital', '$')
        ]
        
        for label, key, unit in metrics:
            value = summary.get(key, 0)
            if unit == '$':
                print(f"{label:<20}: {unit}{value:>10.2f}")
            elif unit == '%':
                print(f"{label:<20}: {value:>10.2f}{unit}")
            else:
                print(f"{label:<20}: {value:>13}")
        
        # معیارهای اضافی اگر موجود باشند
        additional_metrics = [
            ('Profit Factor', 'profit_factor', ''),
            ('Sharpe Ratio', 'sharpe_ratio', ''),
            ('Expectancy', 'expectancy', '%')
        ]
        
        has_additional = any(key in summary for _, key, _ in additional_metrics)
        if has_additional:
            print("\n" + "-"*50)
            print("Additional Metrics:")
            for label, key, unit in additional_metrics:
                if key in summary:
                    value = summary[key]
                    if unit == '%':
                        print(f"{label:<20}: {value:>10.2f}{unit}")
                    else:
                        print(f"{label:<20}: {value:>13.2f}")
        
        print("="*50)
        
        # ارزیابی سریع کیفیت
        _assess_performance_quality(summary)
        
    except Exception as e:
        logger.error(f"Error printing performance: {str(e)}")
        print(f"Error displaying performance: {str(e)}")

def _assess_performance_quality(summary):
    """
    ارزیابی سریع کیفیت عملکرد
    
    Args:
        summary (dict): معیارهای عملکرد
    """
    try:
        assessments = []
        
        # بررسی win rate
        win_rate = summary.get('win_rate', 0)
        if win_rate >= 60:
            assessments.append("✅ Excellent win rate")
        elif win_rate >= 45:
            assessments.append("🟡 Good win rate")
        elif win_rate < 30:
            assessments.append("❌ Low win rate")
        
        # بررسی profit factor
        pf = summary.get('profit_factor', 0)
        if pf >= 2:
            assessments.append("✅ Strong profit factor")
        elif pf >= 1.2:
            assessments.append("🟡 Acceptable profit factor")
        elif pf < 1:
            assessments.append("❌ Negative profit factor")
        
        # بررسی max drawdown
        max_dd = summary.get('max_drawdown', 100)
        if max_dd <= 10:
            assessments.append("✅ Low risk")
        elif max_dd <= 25:
            assessments.append("🟡 Moderate risk")
        elif max_dd > 50:
            assessments.append("❌ High risk")
        
        if assessments:
            print("\n🎯 Quick Assessment:")
            for assessment in assessments:
                print(f"   {assessment}")
        
    except Exception as e:
        logger.error(f"Error in performance assessment: {str(e)}")

def save_performance_csv(summary, filename='performance_report.csv'):
    """
    ذخیره گزارش عملکرد در فایل CSV با سازگاری کامل با main.py
    
    Args:
        summary (dict or pd.DataFrame): دیکشنری یا DataFrame حاوی معیارهای عملکرد
        filename (str): نام فایل برای ذخیره
    """
    try:
        # پشتیبانی از DataFrame (فرمت main.py)
        if hasattr(summary, 'to_dict'):
            if len(summary) > 0:
                summary = summary.iloc[0].to_dict()
            else:
                logger.error("Empty DataFrame provided")
                return
        elif isinstance(summary, pd.DataFrame):
            if len(summary) > 0:
                summary = summary.iloc[0].to_dict()
            else:
                logger.error("Empty DataFrame provided") 
                return
        
        # Validation ورودی
        if not isinstance(summary, dict) or not summary:
            logger.error("Invalid summary data for CSV export")
            raise ValueError("Summary must be a non-empty dictionary")
        
        if not isinstance(filename, str) or not filename.endswith('.csv'):
            logger.warning("Invalid filename, using default")
            filename = 'performance_report.csv'
        
        # اضافه کردن timestamp اگر موجود نباشد
        if 'timestamp' not in summary:
            summary = summary.copy()  # جلوگیری از تغییر original
            summary['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # بررسی وجود فایل
        file_exists = os.path.exists(filename)
        write_header = True
        
        if file_exists:
            try:
                # بررسی سازگاری headers
                with open(filename, 'r', newline='', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    existing_headers = next(reader, [])
                    
                if set(existing_headers) == set(summary.keys()):
                    write_header = False
                else:
                    logger.info("Headers changed, will overwrite file")
                    
            except Exception as e:
                logger.warning(f"Could not read existing file headers: {str(e)}")
        
        # سازگاری کامل با main.py - حفظ فرمت دقیق CSV
        if file_exists:
            try:
                # بررسی سازگاری headers با main.py format
                existing_df = pd.read_csv(filename, nrows=0)
                existing_headers = existing_df.columns.tolist()
                new_headers = list(summary.keys())
                
                # اگر headers مشابه باشند، append کن
                if set(existing_headers).intersection(set(new_headers)):
                    write_header = False
                else:
                    logger.info("Different headers detected, will create new file")
                    
            except Exception as e:
                logger.warning(f"Could not read existing file: {str(e)}")
        
        # نوشتن به روش main.py (pandas style)
        df = pd.DataFrame([summary])
        
        if file_exists and not write_header:
            df.to_csv(filename, mode='a', header=False, index=False)
            logger.info(f"Data appended to existing file: {filename}")
        else:
            df.to_csv(filename, mode='w', header=True, index=False)
            logger.info(f"New CSV file created: {filename}")
        
        print(f"📁 Performance report saved: {filename}")
        
    except Exception as e:
        logger.error(f"Error saving CSV: {str(e)}")
        # Fallback: ذخیره با نام جدید
        try:
            fallback_name = f"performance_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            with open(fallback_name, 'w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=summary.keys())
                writer.writeheader()
                writer.writerow(summary)
            logger.info(f"Saved to fallback file: {fallback_name}")
            print(f"📁 Saved to backup file: {fallback_name}")
        except Exception as backup_error:
            logger.error(f"Fallback save also failed: {str(backup_error)}")
            raise

def validate_summary(summary):
    """
    اعتبارسنجی داده‌های summary
    
    Args:
        summary (dict): دیکشنری عملکرد
        
    Returns:
        dict: summary تصحیح شده
        
    Raises:
        ValueError: اگر داده‌ها نامعتبر باشند
    """
    try:
        if not isinstance(summary, dict):
            raise ValueError("Summary must be a dictionary")
        
        # کلیدهای ضروری
        required_keys = ['total_trades', 'win_rate', 'final_capital']
        missing_keys = [key for key in required_keys if key not in summary]
        
        if missing_keys:
            logger.warning(f"Missing required keys: {missing_keys}")
            # مقادیر پیش‌فرض
            for key in missing_keys:
                summary[key] = 0
        
        # تصحیح مقادیر نامعتبر
        numeric_keys = ['total_trades', 'win_rate', 'avg_win', 'avg_loss', 
                       'max_drawdown', 'final_capital', 'profit_factor', 
                       'sharpe_ratio', 'expectancy']
        
        for key in numeric_keys:
            if key in summary:
                value = summary[key]
                if pd.isna(value) or np.isinf(value):
                    logger.warning(f"Invalid value for {key}: {value}, setting to 0")
                    summary[key] = 0
                elif not isinstance(value, (int, float)):
                    try:
                        summary[key] = float(value)
                    except (ValueError, TypeError):
                        logger.warning(f"Could not convert {key} to number, setting to 0")
                        summary[key] = 0
        
        # محدود کردن win_rate به بازه 0-100
        if 'win_rate' in summary:
            summary['win_rate'] = max(0, min(100, summary['win_rate']))
        
        return summary
        
    except Exception as e:
        logger.error(f"Error validating summary: {str(e)}")
        raise

def load_performance_history(filename='performance_report.csv'):
    """
    بارگذاری تاریخچه عملکرد از فایل CSV
    
    Args:
        filename (str): نام فایل
        
    Returns:
        list: لیست دیکشنری‌های عملکرد
    """
    try:
        if not os.path.exists(filename):
            logger.info(f"Performance history file {filename} not found")
            return []
        
        history = []
        with open(filename, 'r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                # تبدیل مقادیر string به numeric
                validated_row = {}
                for key, value in row.items():
                    try:
                        # تلاش برای تبدیل به عدد
                        if value.replace('.', '').replace('-', '').isdigit():
                            validated_row[key] = float(value)
                        else:
                            validated_row[key] = value
                    except (ValueError, AttributeError):
                        validated_row[key] = value
                
                history.append(validated_row)
        
        logger.info(f"Loaded {len(history)} performance records")
        return history
        
    except Exception as e:
        logger.error(f"Error loading performance history: {str(e)}")
        return []

def compare_performance(current_summary, filename='performance_report.csv'):
    """
    مقایسه عملکرد فعلی با تاریخچه
    
    Args:
        current_summary (dict): عملکرد فعلی
        filename (str): فایل تاریخچه
    """
    try:
        history = load_performance_history(filename)
        
        if len(history) < 1:
            print("📈 No historical data for comparison")
            return
        
        print(f"\n📊 Comparison with {len(history)} previous runs:")
        print("-" * 40)
        
        # مقایسه کلیدی‌ترین معیارها
        key_metrics = ['win_rate', 'profit_factor', 'max_drawdown', 'final_capital']
        
        for metric in key_metrics:
            if metric in current_summary:
                current_value = current_summary[metric]
                historical_values = [run.get(metric, 0) for run in history if metric in run]
                
                if historical_values:
                    avg_historical = np.mean(historical_values)
                    best_historical = max(historical_values) if metric != 'max_drawdown' else min(historical_values)
                    
                    # مقایسه با میانگین
                    if metric == 'max_drawdown':
                        comparison = "better" if current_value < avg_historical else "worse"
                    else:
                        comparison = "better" if current_value > avg_historical else "worse"
                    
                    print(f"{metric.replace('_', ' ').title():<15}: {current_value:>8.2f} "
                          f"(avg: {avg_historical:.2f}, {comparison})")
        
    except Exception as e:
        logger.error(f"Error comparing performance: {str(e)}")

def export_summary_report(summary, filename=None):
    """
    صادرات گزارش خلاصه به فایل متنی
    
    Args:
        summary (dict): معیارهای عملکرد
        filename (str): نام فایل (اختیاری)
    """
    try:
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'summary_report_{timestamp}.txt'
        
        validated_summary = validate_summary(summary.copy())
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("TRADING PERFORMANCE SUMMARY\n")
            f.write("=" * 40 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            for key, value in validated_summary.items():
                formatted_key = key.replace('_', ' ').title()
                if isinstance(value, float):
                    f.write(f"{formatted_key:<20}: {value:>10.2f}\n")
                else:
                    f.write(f"{formatted_key:<20}: {value:>10}\n")
        
        logger.info(f"Summary report exported to {filename}")
        print(f"📄 Summary exported to: {filename}")
        
    except Exception as e:
        logger.error(f"Error exporting summary: {str(e)}")

# اضافه شده برای compatibility با کد موجود
def validate_summary(summary):
    """
    اعتبارسنجی و تصحیح داده‌های summary
    
    Args:
        summary (dict): دیکشنری عملکرد
        
    Returns:
        dict: summary تصحیح شده
    """
    try:
        if not isinstance(summary, dict):
            raise ValueError("Summary must be a dictionary")
        
        # کلیدهای پیش‌فرض
        default_keys = {
            'total_trades': 0,
            'win_rate': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'max_drawdown': 0.0,
            'final_capital': 0.0
        }
        
        # اطمینان از وجود کلیدهای ضروری
        for key, default_value in default_keys.items():
            if key not in summary:
                summary[key] = default_value
                logger.warning(f"Missing {key}, set to default: {default_value}")
        
        # تصحیح مقادیر نامعتبر
        for key, value in summary.items():
            if isinstance(value, (int, float)):
                if np.isnan(value) or np.isinf(value):
                    logger.warning(f"Invalid value for {key}: {value}, setting to 0")
                    summary[key] = 0
                elif key == 'win_rate' and not (0 <= value <= 100):
                    summary[key] = max(0, min(100, value))
                    logger.warning(f"Win rate corrected to valid range: {summary[key]}")
        
        return summary
        
    except Exception as e:
        logger.error(f"Error validating summary: {str(e)}")
        return default_keys.copy()