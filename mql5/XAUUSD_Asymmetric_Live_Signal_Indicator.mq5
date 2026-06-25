//+------------------------------------------------------------------+
//|              XAUUSD Asymmetric Live Signal Indicator             |
//|              Visual indicator only, no trading functions          |
//+------------------------------------------------------------------+
#property copyright "EA project"
#property version   "1.00"
#property strict
#property indicator_chart_window
#property indicator_plots 5
#property indicator_buffers 5

#property indicator_label1 "Long Signal"
#property indicator_type1  DRAW_ARROW
#property indicator_color1 clrLimeGreen
#property indicator_style1 STYLE_SOLID
#property indicator_width1 2

#property indicator_label2 "Short Signal"
#property indicator_type2  DRAW_ARROW
#property indicator_color2 clrTomato
#property indicator_style2 STYLE_SOLID
#property indicator_width2 2

#property indicator_label3 "Entry"
#property indicator_type3  DRAW_LINE
#property indicator_color3 clrDodgerBlue
#property indicator_style3 STYLE_DOT
#property indicator_width3 1

#property indicator_label4 "Stop Loss"
#property indicator_type4  DRAW_LINE
#property indicator_color4 clrRed
#property indicator_style4 STYLE_SOLID
#property indicator_width4 1

#property indicator_label5 "Take Profit"
#property indicator_type5  DRAW_LINE
#property indicator_color5 clrLime
#property indicator_style5 STYLE_SOLID
#property indicator_width5 1

enum LongEntryPriceMode
{
   SIGNAL_HIGH = 0,
   SAR_VALUE = 1
};

input group "Recommended Live Parameters: candidate_03"
input int                AtrShortPeriod = 10;
input int                AtrLongPeriod = 86;
input double             AtrSlMultiplier = 2.0;
input double             AtrTpMultiplier = 2.0;
input double             PsarStep = 0.03;
input double             PsarMaximum = 0.20;
input int                BuyStopOffsetPoints = 69;
input LongEntryPriceMode LongEntryMode = SIGNAL_HIGH;
input int                PendingOrderExpiryBars = 13;

input group "Visuals"
input int                SignalArrowOffsetPoints = 80;
input int                LevelLineBars = 0;
input bool               DrawOnlyClosedBars = true;
input bool               EnableAlerts = false;

double LongSignalBuffer[];
double ShortSignalBuffer[];
double EntryBuffer[];
double StopLossBuffer[];
double TakeProfitBuffer[];

double PsarValues[];
double AtrShortValues[];
double AtrLongValues[];

datetime LastAlertBarTime = 0;

//+------------------------------------------------------------------+
//| Custom indicator initialization                                  |
//+------------------------------------------------------------------+
int OnInit()
{
   SetIndexBuffer(0, LongSignalBuffer, INDICATOR_DATA);
   SetIndexBuffer(1, ShortSignalBuffer, INDICATOR_DATA);
   SetIndexBuffer(2, EntryBuffer, INDICATOR_DATA);
   SetIndexBuffer(3, StopLossBuffer, INDICATOR_DATA);
   SetIndexBuffer(4, TakeProfitBuffer, INDICATOR_DATA);

   PlotIndexSetInteger(0, PLOT_ARROW, 233);
   PlotIndexSetInteger(1, PLOT_ARROW, 234);

   for(int plot = 0; plot < 5; plot++)
      PlotIndexSetDouble(plot, PLOT_EMPTY_VALUE, EMPTY_VALUE);

   IndicatorSetString(INDICATOR_SHORTNAME, "XAUUSD Asymmetric Live Signals c03");
   IndicatorSetInteger(INDICATOR_DIGITS, _Digits);
   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//| Custom indicator calculation                                     |
//+------------------------------------------------------------------+
int OnCalculate(
   const int rates_total,
   const int prev_calculated,
   const datetime &time[],
   const double &open[],
   const double &high[],
   const double &low[],
   const double &close[],
   const long &tick_volume[],
   const long &volume[],
   const int &spread[]
)
{
   int min_bars = MathMax(AtrShortPeriod, AtrLongPeriod) + 3;
   if(rates_total < min_bars)
      return 0;

   ArraySetAsSeries(LongSignalBuffer, true);
   ArraySetAsSeries(ShortSignalBuffer, true);
   ArraySetAsSeries(EntryBuffer, true);
   ArraySetAsSeries(StopLossBuffer, true);
   ArraySetAsSeries(TakeProfitBuffer, true);

   ArrayResize(PsarValues, rates_total);
   ArrayResize(AtrShortValues, rates_total);
   ArrayResize(AtrLongValues, rates_total);
   ArraySetAsSeries(PsarValues, false);
   ArraySetAsSeries(AtrShortValues, false);
   ArraySetAsSeries(AtrLongValues, false);

   double high_chrono[];
   double low_chrono[];
   double close_chrono[];
   ArrayResize(high_chrono, rates_total);
   ArrayResize(low_chrono, rates_total);
   ArrayResize(close_chrono, rates_total);
   ArraySetAsSeries(high_chrono, false);
   ArraySetAsSeries(low_chrono, false);
   ArraySetAsSeries(close_chrono, false);

   bool high_series = ArrayGetAsSeries(high);
   bool low_series = ArrayGetAsSeries(low);
   bool close_series = ArrayGetAsSeries(close);
   bool time_series = ArrayGetAsSeries(time);

   for(int i = 0; i < rates_total; i++)
   {
      int series_src = rates_total - 1 - i;
      int high_src = high_series ? series_src : i;
      int low_src = low_series ? series_src : i;
      int close_src = close_series ? series_src : i;

      high_chrono[i] = high[high_src];
      low_chrono[i] = low[low_src];
      close_chrono[i] = close[close_src];

      LongSignalBuffer[i] = EMPTY_VALUE;
      ShortSignalBuffer[i] = EMPTY_VALUE;
      EntryBuffer[i] = EMPTY_VALUE;
      StopLossBuffer[i] = EMPTY_VALUE;
      TakeProfitBuffer[i] = EMPTY_VALUE;
   }

   CalcProjectPsar(high_chrono, low_chrono, rates_total, PsarStep, PsarMaximum, PsarValues);
   CalcProjectAtr(high_chrono, low_chrono, close_chrono, rates_total, AtrShortPeriod, AtrShortValues);
   CalcProjectAtr(high_chrono, low_chrono, close_chrono, rates_total, AtrLongPeriod, AtrLongValues);

   double offset = BuyStopOffsetPoints * _Point;
   double arrow_offset = SignalArrowOffsetPoints * _Point;
   int last_closed_chrono = rates_total - 1;
   if(DrawOnlyClosedBars)
      last_closed_chrono = rates_total - 2;

   for(int i = 2; i <= last_closed_chrono; i++)
   {
      if(!IsValid(PsarValues[i]) || !IsValid(PsarValues[i - 1]) ||
         !IsValid(AtrShortValues[i]) || !IsValid(AtrLongValues[i]))
      {
         continue;
      }

      bool long_signal = (PsarValues[i] > high_chrono[i - 1] &&
                          PsarValues[i - 1] <= high_chrono[i - 2]);
      bool short_signal = (PsarValues[i] > high_chrono[i] &&
                           PsarValues[i - 1] < high_chrono[i - 1]);

      if(long_signal)
      {
         double entry_base = (LongEntryMode == SAR_VALUE) ? PsarValues[i] : high_chrono[i];
         double entry = NormalizeDouble(entry_base + offset, _Digits);
         double sl = NormalizeDouble(entry - AtrShortValues[i] * AtrSlMultiplier, _Digits);
         double tp = NormalizeDouble(entry + AtrLongValues[i] * AtrTpMultiplier, _Digits);
         PlotSignalLevels(rates_total, i, true, entry, sl, tp, low_chrono[i] - arrow_offset);
      }

      if(short_signal)
      {
         double entry = NormalizeDouble(close_chrono[i], _Digits);
         double sl = NormalizeDouble(entry + AtrShortValues[i] * AtrSlMultiplier, _Digits);
         double tp = NormalizeDouble(entry - AtrLongValues[i] * AtrTpMultiplier, _Digits);
         PlotSignalLevels(rates_total, i, false, entry, sl, tp, high_chrono[i] + arrow_offset);
      }
   }

   if(EnableAlerts)
      AlertLatestSignal(rates_total, time, time_series);

   return rates_total;
}

//+------------------------------------------------------------------+
//| ATR with the same Wilder smoothing used by the Python backtest    |
//+------------------------------------------------------------------+
void CalcProjectAtr(
   const double &high_chrono[],
   const double &low_chrono[],
   const double &close_chrono[],
   const int n,
   const int period,
   double &result[]
)
{
   for(int i = 0; i < n; i++)
      result[i] = EMPTY_VALUE;

   if(n < period + 1)
      return;

   double tr[];
   ArrayResize(tr, n - 1);
   ArraySetAsSeries(tr, false);

   for(int i = 1; i < n; i++)
   {
      double range1 = high_chrono[i] - low_chrono[i];
      double range2 = MathAbs(high_chrono[i] - close_chrono[i - 1]);
      double range3 = MathAbs(low_chrono[i] - close_chrono[i - 1]);
      tr[i - 1] = MathMax(range1, MathMax(range2, range3));
   }

   double sum = 0.0;
   for(int j = 0; j < period; j++)
      sum += tr[j];

   result[period] = sum / period;
   for(int i = period + 1; i < n; i++)
   {
      int tr_idx = i - 1;
      result[i] = (result[i - 1] * (period - 1) + tr[tr_idx]) / period;
   }
}

//+------------------------------------------------------------------+
//| PSAR implementation matching src/indicators.py                    |
//+------------------------------------------------------------------+
void CalcProjectPsar(
   const double &high_chrono[],
   const double &low_chrono[],
   const int n,
   const double step,
   const double maximum,
   double &result[]
)
{
   for(int i = 0; i < n; i++)
      result[i] = EMPTY_VALUE;

   if(n < 2)
      return;

   double c0 = (high_chrono[0] + low_chrono[0]) / 2.0;
   double c1 = (high_chrono[1] + low_chrono[1]) / 2.0;
   int trend;
   double ep;

   if(c1 > c0)
   {
      trend = 1;
      ep = MathMax(high_chrono[0], high_chrono[1]);
      result[0] = MathMin(low_chrono[0], low_chrono[1]);
   }
   else
   {
      trend = -1;
      ep = MathMin(low_chrono[0], low_chrono[1]);
      result[0] = MathMax(high_chrono[0], high_chrono[1]);
   }

   double af = step;

   for(int i = 1; i < n; i++)
   {
      double prev_sar = result[i - 1];

      if(trend == 1)
      {
         double sar_candidate = prev_sar + af * (ep - prev_sar);

         if(i >= 2)
            sar_candidate = MathMin(sar_candidate, MathMin(low_chrono[i - 1], low_chrono[i - 2]));
         else
            sar_candidate = MathMin(sar_candidate, low_chrono[i - 1]);

         sar_candidate = MathMin(sar_candidate, low_chrono[i]);

         if(low_chrono[i] < prev_sar)
         {
            result[i] = ep;
            trend = -1;
            ep = low_chrono[i];
            af = step;
         }
         else
         {
            result[i] = sar_candidate;
            if(high_chrono[i] > ep)
            {
               ep = high_chrono[i];
               af = MathMin(af + step, maximum);
            }
         }
      }
      else
      {
         double sar_candidate = prev_sar - af * (prev_sar - ep);

         if(i >= 2)
            sar_candidate = MathMax(sar_candidate, MathMax(high_chrono[i - 1], high_chrono[i - 2]));
         else
            sar_candidate = MathMax(sar_candidate, high_chrono[i - 1]);

         sar_candidate = MathMax(sar_candidate, high_chrono[i]);

         if(high_chrono[i] > prev_sar)
         {
            result[i] = ep;
            trend = 1;
            ep = high_chrono[i];
            af = step;
         }
         else
         {
            result[i] = sar_candidate;
            if(low_chrono[i] < ep)
            {
               ep = low_chrono[i];
               af = MathMin(af + step, maximum);
            }
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Plot one signal and its entry/SL/TP line segment                  |
//+------------------------------------------------------------------+
void PlotSignalLevels(
   const int rates_total,
   const int chrono_index,
   const bool is_long,
   const double entry,
   const double sl,
   const double tp,
   const double arrow_price
)
{
   int buffer_index = rates_total - 1 - chrono_index;

   if(is_long)
      LongSignalBuffer[buffer_index] = arrow_price;
   else
      ShortSignalBuffer[buffer_index] = arrow_price;

   int bars = (LevelLineBars > 0) ? LevelLineBars : PendingOrderExpiryBars;
   bars = MathMax(1, bars);
   for(int k = 0; k < bars; k++)
   {
      int idx = buffer_index - k;
      if(idx < 0)
         break;

      EntryBuffer[idx] = entry;
      StopLossBuffer[idx] = sl;
      TakeProfitBuffer[idx] = tp;
   }
}

//+------------------------------------------------------------------+
//| Optional alert for the latest closed-bar signal                   |
//+------------------------------------------------------------------+
void AlertLatestSignal(const int rates_total, const datetime &time[], const bool time_series)
{
   int latest_chrono = DrawOnlyClosedBars ? rates_total - 2 : rates_total - 1;
   if(latest_chrono < 2)
      return;

   int buffer_index = rates_total - 1 - latest_chrono;
   bool has_long = (LongSignalBuffer[buffer_index] != EMPTY_VALUE);
   bool has_short = (ShortSignalBuffer[buffer_index] != EMPTY_VALUE);

   if(!has_long && !has_short)
      return;

   int time_index = time_series ? buffer_index : latest_chrono;
   datetime bar_time = time[time_index];
   if(bar_time == LastAlertBarTime)
      return;

   LastAlertBarTime = bar_time;
   string direction = has_long ? "LONG Buy Stop setup" : "SHORT market setup";
   string message = StringFormat("%s %s: %s, Entry %.2f, SL %.2f, TP %.2f",
                                 _Symbol,
                                 EnumToString((ENUM_TIMEFRAMES)_Period),
                                 direction,
                                 EntryBuffer[buffer_index],
                                 StopLossBuffer[buffer_index],
                                 TakeProfitBuffer[buffer_index]);
   Alert(message);
}

bool IsValid(const double value)
{
   return (value != EMPTY_VALUE && MathIsValidNumber(value));
}
