import numpy as np
import pandas as pd
import pytest

from utils import (
    calculate_cost_basis_per_time,
    allocate_weekly_investment,
    find_worst_losses,
    get_shares_to_sell_from_losses,
    find_and_get_shares_from_losses,
)


def test_weight_is_constant_per_stock_uses_first_transaction_date():
    transactions = pd.DataFrame(
        {
            'Symbol': ['A', 'A', 'B'],
            'Activity Type': ['Bought', 'Bought', 'Bought'],
            'Quantity #': [10, 5, 8],
            'Amount $': [-100.0, -80.0, -50.0],
            'Price $': [10.0, 16.0, 6.25],
            'Activity/Trade Date': [
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-01-10'),
                pd.Timestamp('2024-02-01'),
            ],
        }
    )

    decay_rate = 0.02
    reference_date = pd.Timestamp('2024-01-30')

    result = calculate_cost_basis_per_time(
        transactions,
        decay_rate=decay_rate,
        reference_date=reference_date,
    )

    stock_a = result[result['Ticker'] == 'A'].iloc[0]
    first_days_ago = (reference_date - pd.Timestamp('2024-01-01')).days
    expected_weight = 1 - np.exp(-decay_rate * first_days_ago)
    expected_weighted_cost_per_day = (180.0 * expected_weight) / 9

    assert stock_a['Weighted Cost per Day'] == pytest.approx(expected_weighted_cost_per_day)


def test_single_day_holding_is_included_with_one_day_denominator():
    transactions = pd.DataFrame(
        {
            'Symbol': ['GCO'],
            'Activity Type': ['Bought'],
            'Quantity #': [2],
            'Amount $': [-100.0],
            'Price $': [50.0],
            'Activity/Trade Date': [pd.Timestamp('2026-12-17')],
        }
    )

    result = calculate_cost_basis_per_time(
        transactions,
        decay_rate=0,
        reference_date=pd.Timestamp('2026-12-25'),
    )

    assert result['Ticker'].tolist() == ['GCO']
    assert result.loc[0, 'Days Held'] == 1
    assert result.loc[0, 'Cost per Day'] == pytest.approx(100.0)
    assert result.loc[0, 'Weighted Cost per Day'] == pytest.approx(100.0)


def test_sold_activity_counts_as_sales():
    transactions = pd.DataFrame(
        {
            'Symbol': ['A', 'A'],
            'Activity Type': ['Bought', 'Sold'],
            'Quantity #': [10, -5],
            'Amount $': [-100.0, 60.0],
            'Price $': [10.0, 12.0],
            'Activity/Trade Date': [
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-01-15'),
            ],
        }
    )

    result = calculate_cost_basis_per_time(transactions, decay_rate=0, reference_date=pd.Timestamp('2024-01-20'))
    stock_a = result[result['Ticker'] == 'A'].iloc[0]

    assert stock_a['Total Buy Cost'] == 100.0
    assert stock_a['Total Sell Proceeds'] == 60.0
    assert stock_a['Net Cost'] == 40.0


def test_missing_activity_uses_negative_amount_as_buy():
    transactions = pd.DataFrame(
        {
            'Symbol': ['A', 'A'],
            'Activity Type': [None, 'Sell'],
            'Quantity #': [10, -5],
            'Amount $': [-100.0, 60.0],
            'Price $': [10.0, 12.0],
            'Activity/Trade Date': [
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-01-15'),
            ],
        }
    )

    result = calculate_cost_basis_per_time(transactions, decay_rate=0, reference_date=pd.Timestamp('2024-01-20'))
    stock_a = result[result['Ticker'] == 'A'].iloc[0]

    assert stock_a['Total Buy Cost'] == 100.0
    assert stock_a['Total Sell Proceeds'] == 60.0
    assert stock_a['Net Cost'] == 40.0


def test_dividend_activity_is_not_counted_as_sell_proceeds():
    transactions = pd.DataFrame(
        {
            'Symbol': ['A', 'A'],
            'Activity Type': ['Bought', 'Dividend'],
            'Quantity #': [10, 0],
            'Amount $': [-100.0, 10.0],
            'Price $': [10.0, 0.0],
            'Activity/Trade Date': [
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-01-15'),
            ],
        }
    )

    result = calculate_cost_basis_per_time(transactions, decay_rate=0, reference_date=pd.Timestamp('2024-01-20'))
    stock_a = result[result['Ticker'] == 'A'].iloc[0]

    assert stock_a['Total Buy Cost'] == 100.0
    assert stock_a['Total Sell Proceeds'] == 0.0
    assert stock_a['Total Dividend Payout'] == 10.0
    assert stock_a['Net Cost'] == 100.0


def test_negative_dividend_activity_is_treated_as_buy_reinvestment():
    transactions = pd.DataFrame(
        {
            'Symbol': ['A', 'A'],
            'Activity Type': ['Bought', 'Dividend'],
            'Quantity #': [10, 0],
            'Amount $': [-100.0, -10.0],
            'Price $': [10.0, 0.0],
            'Activity/Trade Date': [
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-01-15'),
            ],
        }
    )

    result = calculate_cost_basis_per_time(transactions, decay_rate=0, reference_date=pd.Timestamp('2024-01-20'))
    stock_a = result[result['Ticker'] == 'A'].iloc[0]

    assert stock_a['Total Buy Cost'] == 110.0
    assert stock_a['Total Sell Proceeds'] == 0.0
    assert stock_a['Total Dividend Payout'] == 0.0
    assert stock_a['Net Cost'] == 110.0


def test_sign_of_amount_and_quantity_controls_transaction_type():
    transactions = pd.DataFrame(
        {
            'Symbol': ['A', 'A', 'A', 'A'],
            'Activity Type': ['Bought', 'Bought', 'Sell', 'Cash Dividend'],
            'Quantity #': [10, -5, 0, None],
            'Amount $': [-100.0, 80.0, 12.0, 15.0],
            'Price $': [10.0, 16.0, 0.0, 0.0],
            'Activity/Trade Date': [
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-01-15'),
                pd.Timestamp('2024-01-20'),
                pd.Timestamp('2024-01-22'),
            ],
        }
    )

    result = calculate_cost_basis_per_time(transactions, decay_rate=0, reference_date=pd.Timestamp('2024-01-25'))
    stock_a = result[result['Ticker'] == 'A'].iloc[0]

    assert stock_a['Total Buy Cost'] == 100.0
    assert stock_a['Total Sell Proceeds'] == 80.0
    assert stock_a['Total Dividend Payout'] == 27.0
    assert stock_a['Net Cost'] == 20.0


def test_zero_quantity_positive_cash_entry_counts_as_dividend_payout():
    transactions = pd.DataFrame(
        {
            'Symbol': ['A', 'A'],
            'Activity Type': ['Bought', 0],
            'Quantity #': [10, 0],
            'Amount $': [-100.0, 4.73],
            'Price $': [10.0, 0.0],
            'Activity/Trade Date': [
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-01-15'),
            ],
        }
    )

    result = calculate_cost_basis_per_time(transactions, decay_rate=0, reference_date=pd.Timestamp('2024-01-20'))
    stock_a = result[result['Ticker'] == 'A'].iloc[0]

    assert stock_a['Total Buy Cost'] == 100.0
    assert stock_a['Total Sell Proceeds'] == 0.0
    assert stock_a['Total Dividend Payout'] == 4.73
    assert stock_a['Net Cost'] == 100.0


def test_allocate_weekly_investment_respects_stock_buy_cap():
    cost_basis_df = pd.DataFrame(
        {
            'Ticker': ['A', 'B'],
            'Weighted Cost per Day': [0.1, 0.2],
            'Net Cost': [0.0, 0.0],
            'Total Shares': [0, 0],
            'Days Held': [0, 0],
        }
    )
    price_df = pd.DataFrame(
        {
            'Ticker': ['A', 'B'],
            'CurrentPrice($)': [100.0, 100.0],
        }
    )
    transactions_df = pd.DataFrame(
        columns=['Symbol', 'Activity Type', 'Quantity #', 'Amount $', 'Activity/Trade Date']
    )

    allocation_df, _ = allocate_weekly_investment(
        cost_basis_df,
        price_df,
        weekly_new_amount=500,
        transactions_df=transactions_df,
        decay_rate=0,
        reference_date=pd.Timestamp('2024-01-20'),
        max_stock_buy=250.0,
    )

    merged = allocation_df.merge(price_df, on='Ticker', how='left')
    assert (merged['Shares to Buy'] * merged['CurrentPrice($)']).le(250.0).all()


def test_allocate_weekly_investment_excludes_configured_tickers():
    cost_basis_df = pd.DataFrame(
        {
            'Ticker': ['A', 'B'],
            'Weighted Cost per Day': [0.1, 0.2],
            'Net Cost': [0.0, 0.0],
            'Total Shares': [0, 0],
            'Days Held': [0, 0],
        }
    )
    price_df = pd.DataFrame(
        {
            'Ticker': ['A', 'B'],
            'CurrentPrice($)': [100.0, 100.0],
        }
    )
    transactions_df = pd.DataFrame(
        columns=['Symbol', 'Activity Type', 'Quantity #', 'Amount $', 'Activity/Trade Date']
    )

    allocation_df, _ = allocate_weekly_investment(
        cost_basis_df,
        price_df,
        weekly_new_amount=500,
        transactions_df=transactions_df,
        decay_rate=0,
        reference_date=pd.Timestamp('2024-01-20'),
        max_stock_buy=250.0,
        excluded_tickers=['A'],
    )

    assert 'A' not in allocation_df['Ticker'].values
    assert set(allocation_df['Ticker']) == {'B'}


def test_find_worst_losses_reaches_target_with_worst_lots():
    transactions = pd.DataFrame(
        {
            'Symbol': ['A', 'A', 'B', 'B'],
            'Activity Type': ['Bought', 'Bought', 'Bought', 'Bought'],
            'Quantity #': [10, 10, 20, 5],
            'Price $': [100, 80, 50, 40],
            'Amount $': [-1000, -800, -1000, -200],
            'Activity/Trade Date': [
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-02-01'),
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-02-01'),
            ],
        }
    )

    result = find_worst_losses(
        transactions,
        {'A': 50, 'B': 50},
        target_loss=300,
        whole_shares=True,
    )

    assert result['Total Loss'].iloc[0] >= 300
    assert set(result['Ticker']) == {'A'}


def test_find_worst_losses_minimizes_distinct_stocks():
    transactions = pd.DataFrame(
        {
            'Symbol': ['A', 'B', 'C'],
            'Activity Type': ['Bought', 'Bought', 'Bought'],
            'Quantity #': [10, 10, 10],
            'Price $': [100, 100, 100],
            'Amount $': [-1000, -1000, -1000],
            'Activity/Trade Date': [
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-01-01'),
            ],
        }
    )

    result = find_worst_losses(
        transactions,
        {'A': 40, 'B': 70, 'C': 70},
        target_loss=500,
        whole_shares=True,
    )

    assert set(result['Ticker']) == {'A'}


def test_find_worst_losses_accounts_for_existing_sales():
    transactions = pd.DataFrame(
        {
            'Symbol': ['A', 'A'],
            'Activity Type': ['Bought', 'Sold'],
            'Quantity #': [10, -5],
            'Price $': [100, 60],
            'Amount $': [-1000, 300],
            'Activity/Trade Date': [
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-06-01'),
            ],
        }
    )

    result = find_worst_losses(transactions, {'A': 50}, target_loss=300)

    assert len(result) == 1
    assert result.iloc[0]['Shares to Sell'] == 5
    assert result.iloc[0]['Estimated Loss'] == 250


def test_get_shares_to_sell_from_losses_allocates_equal_sale_values():
    transactions = {
        'A': pd.DataFrame({
            'Symbol': ['A', 'A'],
            'Activity Type': ['Bought', 'Bought'],
            'Quantity #': [10, 10],
            'Price $': [100.0, 60.0],
            'Amount $': [-1000.0, -600.0],
            'Activity/Trade Date': ['2024-01-01', '2024-02-01'],
        }),
        'B': pd.DataFrame({
            'Symbol': ['B'],
            'Activity Type': ['Bought'],
            'Quantity #': [10],
            'Price $': [80.0],
            'Amount $': [-800.0],
            'Activity/Trade Date': ['2024-01-01'],
        }),
    }
    aaii = pd.DataFrame({
        'Ticker': ['A', 'B'],
        'CurrentPrice($)': [50.0, 40.0],
        'Market Value': [1000.0, 400.0],
    })

    result = get_shares_to_sell_from_losses(['A', 'B'], 100.0, aaii, transactions)

    assert result['Ticker'].tolist() == ['A', 'B']
    assert result['Sale Value'].tolist() == pytest.approx([50.0, 80.0])
    assert result.loc[result['Ticker'] == 'A', 'Shares to Sell'].iloc[0] == pytest.approx(1.0)
    assert result.loc[result['Ticker'] == 'B', 'Shares to Sell'].iloc[0] == pytest.approx(2.0)
    assert result['Total Loss'].iloc[0] == pytest.approx(130.0)


def test_get_shares_to_sell_from_losses_never_recommends_fractional_shares():
    transactions = pd.DataFrame({
        'Symbol': ['A'],
        'Activity Type': ['Bought'],
        'Quantity #': [1.7],
        'Price $': [100.0],
        'Amount $': [-170.0],
        'Activity/Trade Date': ['2024-01-01'],
    })
    aaii = pd.DataFrame({
        'Ticker': ['A'],
        'CurrentPrice($)': [50.0],
        'Market Value': [85.0],
    })

    result = get_shares_to_sell_from_losses(['A'], 50.0, aaii, transactions)

    assert result['Shares to Sell'].tolist() == [1]
    assert result['Estimated Loss'].iloc[0] == pytest.approx(50.0)


def test_get_shares_to_sell_from_losses_uses_highest_remaining_basis_lot():
    transactions = pd.DataFrame({
        'Symbol': ['A', 'A', 'A'],
        'Activity Type': ['Bought', 'Bought', 'Sold'],
        'Quantity #': [2, 5, -1],
        'Price $': [100.0, 80.0, 60.0],
        'Amount $': [-200.0, -400.0, 60.0],
        'Activity/Trade Date': ['2024-01-01', '2024-02-01', '2024-03-01'],
    })
    aaii = pd.DataFrame({
        'Ticker': ['A'],
        'CurrentPrice($)': [50.0],
        'Market Value': [300.0],
    })

    result = get_shares_to_sell_from_losses(['A'], 50.0, aaii, transactions)

    assert result['Shares to Sell'].iloc[0] == pytest.approx(1.0)
    assert result['Estimated Loss'].iloc[0] == pytest.approx(50.0)


def test_find_and_get_shares_from_losses_skips_excluded_and_recent_lots():
    old_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=45)
    recent_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=10)
    transactions = {
        'A': pd.DataFrame({
            'Activity Type': ['Bought'],
            'Quantity #': [10],
            'Price $': [100.0],
            'Amount $': [-1000.0],
            'Activity/Trade Date': [old_date],
        }),
        'B': pd.DataFrame({
            'Activity Type': ['Bought'],
            'Quantity #': [10],
            'Price $': [100.0],
            'Amount $': [-1000.0],
            'Activity/Trade Date': [old_date],
        }),
        'C': pd.DataFrame({
            'Activity Type': ['Bought'],
            'Quantity #': [10],
            'Price $': [100.0],
            'Amount $': [-1000.0],
            'Activity/Trade Date': [recent_date],
        }),
    }
    aaii = pd.DataFrame({
        'Ticker': ['A', 'B', 'C'],
        'CurrentPrice($)': [50.0, 60.0, 40.0],
    })

    result = find_and_get_shares_from_losses(['A'], 300.0, aaii, transactions)

    assert result['Ticker'].tolist() == ['B']
    assert result['Shares to Sell'].tolist() == [8]
    assert result['Estimated Loss'].tolist() == pytest.approx([320.0])
    assert result['Total Loss'].iloc[0] == pytest.approx(320.0)


def test_find_and_get_shares_from_losses_uses_highest_basis_transaction_first():
    old_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=45)
    transactions = {
        'A': pd.DataFrame({
            'Activity Type': ['Bought'],
            'Quantity #': [1],
            'Price $': [120.0],
            'Amount $': [-120.0],
            'Activity/Trade Date': [old_date],
        }),
        'B': pd.DataFrame({
            'Activity Type': ['Bought'],
            'Quantity #': [10],
            'Price $': [100.0],
            'Amount $': [-1000.0],
            'Activity/Trade Date': [old_date],
        }),
    }
    aaii = pd.DataFrame({
        'Ticker': ['A', 'B'],
        'CurrentPrice($)': [80.0, 50.0],
    })

    result = find_and_get_shares_from_losses([], 30.0, aaii, transactions)

    assert result['Ticker'].tolist() == ['A']
    assert result['Shares to Sell'].tolist() == [1]
    assert result['Estimated Loss'].tolist() == pytest.approx([40.0])
