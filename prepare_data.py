import pandas as pd
import numpy as np
import os

# Имя скачанного файла
input_filename = 'Inventory Management E-Grocery - InventoryData.csv' 

if not os.path.exists(input_filename):
    print(f"Ошибка: Файл {input_filename} не найден!")
else:
    df = pd.read_csv(input_filename)
    
    # Переименовываем колонки под ваши нужды
    df = df.rename(columns={
        'Category': 'ppe_type',
        'Quantity_On_Hand': 'stock_balance',
        'Lead_Time_Days': 'supplier_lead_time',
        'Expiry_Date': 'expiry_date',
        'Received_Date': 'date'
    })

    # Создаем заглушки для колонок, которых может не быть в датасете
    if 'expiry_date' not in df.columns:
        df['expiry_date'] = pd.to_datetime('2025-12-31') 
    if 'date' not in df.columns:
        df['date'] = pd.to_datetime('2024-01-01') 
    if 'issued_qty' not in df.columns:
        df['issued_qty'] = df['stock_balance'] * 0.2

    # 4. Создаем логичный target_shortage
    # Дефицит наступает, если: срок поставки долгий (> 7) ИЛИ остаток маленький (< медианы)
    np.random.seed(42)
    
    lead_time_condition = df['supplier_lead_time'] > 7
    stock_condition = df['stock_balance'] < df['stock_balance'].median()
    
    # Идеальное правило
    ideal_target = (lead_time_condition | stock_condition).astype(int)
    
    # Переворачиваем 5% ответов (шум), чтобы не было 100% точности
    noise = np.random.rand(len(df)) < 0.05
    df['target_shortage'] = np.where(noise, 1 - ideal_target, ideal_target)

    # Выбираем только нужные колонки
    final_columns = ['date', 'expiry_date', 'ppe_type', 'stock_balance', 
                     'supplier_lead_time', 'issued_qty', 'target_shortage']
    df_final = df[final_columns]

    # Сохраняем в папку data
    os.makedirs('data', exist_ok=True)
    df_final.to_csv('data/ppe_data.csv', index=False)
    
    print("УСПЕХ! Файл data/ppe_data.csv создан.")
    print("Дефицитов (1):", df_final['target_shortage'].sum(), "из", len(df_final))