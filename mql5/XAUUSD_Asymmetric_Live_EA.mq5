//+------------------------------------------------------------------+
//|                    XAUUSD Asymmetric Live EA                     |
//|                    Candidate 03 live parameters                  |
//+------------------------------------------------------------------+
#property copyright "EA project"
#property version   "1.00"
#property strict

#include <Trade/Trade.mqh>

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
input double             AtrLongTrailMultiplier = 1.7;
input double             PsarStep = 0.03;
input double             PsarMaximum = 0.20;
input int                BuyStopOffsetPoints = 69;
input LongEntryPriceMode LongEntryMode = SIGNAL_HIGH;
input int                PendingOrderExpiryBars = 13;
input int                ShortFixedTrailPoints = 499;
input double             StrategyPointValue = 0.01; // Project convention: XAUUSD 1 point = $0.01

input group "Risk"
input bool               UseRiskPercent = true;
input double             RiskPerTradePct = 1.0;
input double             FixedLotSize = 0.10;
input double             MinLotSize = 0.01;
input double             MaxLotSize = 10.0;

input group "Execution"
input long               MagicNumber = 26062403;
input int                DeviationPoints = 20;
input int                MaxSpreadPoints = 0;
input bool               AllowTrading = true;
input bool               AllowHedging = false;
input bool               AllowPyramiding = false;

input group "News Filter"
input bool               UseNewsFilter = true;
input int                NewsWeekday = 5;       // MQL5: Sunday=0, Friday=5
input string             NewsStartTime = "20:00";
input string             NewsEndTime = "22:00";

input group "Visuals"
input bool               DrawSignals = true;
input bool               DrawProjectSar = true;
input int                SarHistoryBars = 200;
input bool               DrawAtrPanel = true;
input int                SignalArrowOffsetPoints = 80;
input int                LevelLineBars = 0;
input bool               DeleteVisualsOnRemove = false;

CTrade Trade;
datetime LastBarTime = 0;

double PsarValues[];
double AtrShortValues[];
double AtrLongValues[];

//+------------------------------------------------------------------+
//| Expert initialization                                             |
//+------------------------------------------------------------------+
int OnInit()
{
   Trade.SetExpertMagicNumber(MagicNumber);
   Trade.SetDeviationInPoints(DeviationPoints);
   Trade.SetTypeFillingBySymbol(_Symbol);

   ArraySetAsSeries(PsarValues, false);
   ArraySetAsSeries(AtrShortValues, false);
   ArraySetAsSeries(AtrLongValues, false);

   Print("XAUUSD Asymmetric Live EA initialized. Symbol=", _Symbol,
         ", Period=", EnumToString((ENUM_TIMEFRAMES)_Period));
   return INIT_SUCCEEDED;
}

void OnDeinit(const int reason)
{
   if(DeleteVisualsOnRemove)
      DeleteObjectsByPrefix("XAU_ASYM_");
}

//+------------------------------------------------------------------+
//| Expert tick                                                       |
//+------------------------------------------------------------------+
void OnTick()
{
   ManageOpenPosition();
   CleanupExpiredPendingOrders();

   datetime bar_time = iTime(_Symbol, _Period, 0);
   if(bar_time == 0 || bar_time == LastBarTime)
      return;

   LastBarTime = bar_time;
   ProcessNewBar();
}

//+------------------------------------------------------------------+
//| Evaluate the last closed bar and create orders                    |
//+------------------------------------------------------------------+
void ProcessNewBar()
{
   int min_bars = MathMax(AtrShortPeriod, AtrLongPeriod) + 5;
   int bars_to_copy = MathMax(min_bars + 50, 500);

   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   int copied = CopyRates(_Symbol, _Period, 0, bars_to_copy, rates);
   if(copied < min_bars)
   {
      Print("Not enough bars for signal calculation. copied=", copied);
      return;
   }

   double high_chrono[];
   double low_chrono[];
   double close_chrono[];
   ArrayResize(high_chrono, copied);
   ArrayResize(low_chrono, copied);
   ArrayResize(close_chrono, copied);
   ArraySetAsSeries(high_chrono, false);
   ArraySetAsSeries(low_chrono, false);
   ArraySetAsSeries(close_chrono, false);

   for(int i = 0; i < copied; i++)
   {
      int src = copied - 1 - i;
      high_chrono[i] = rates[src].high;
      low_chrono[i] = rates[src].low;
      close_chrono[i] = rates[src].close;
   }

   ArrayResize(PsarValues, copied);
   ArrayResize(AtrShortValues, copied);
   ArrayResize(AtrLongValues, copied);
   CalcProjectPsar(high_chrono, low_chrono, copied, PsarStep, PsarMaximum, PsarValues);
   CalcProjectAtr(high_chrono, low_chrono, close_chrono, copied, AtrShortPeriod, AtrShortValues);
   CalcProjectAtr(high_chrono, low_chrono, close_chrono, copied, AtrLongPeriod, AtrLongValues);

   UpdateSarAndAtrDisplay(rates, copied);

   int signal_i = copied - 2; // last closed bar
   if(signal_i < 2)
      return;

   if(!IsValid(PsarValues[signal_i]) || !IsValid(PsarValues[signal_i - 1]) ||
      !IsValid(AtrShortValues[signal_i]) || !IsValid(AtrLongValues[signal_i]))
   {
      return;
   }

   bool long_signal = (PsarValues[signal_i] > high_chrono[signal_i - 1] &&
                       PsarValues[signal_i - 1] <= high_chrono[signal_i - 2]);
   bool short_signal = (PsarValues[signal_i] > high_chrono[signal_i] &&
                        PsarValues[signal_i - 1] < high_chrono[signal_i - 1]);

   if(!long_signal && !short_signal)
      return;

   datetime signal_time = rates[1].time;

   if(IsNewsBlocked(TimeCurrent()))
   {
      Print("Signal blocked by news filter at ", TimeToString(TimeCurrent()));
      if(DrawSignals)
         DrawBlockedSignal(signal_time, long_signal, high_chrono[signal_i], low_chrono[signal_i]);
      return;
   }

   if(!CanOpenNewTrade())
   {
      Print("Signal ignored because an open position or pending order already exists.");
      return;
   }

   if(MaxSpreadPoints > 0 && CurrentSpreadPoints() > MaxSpreadPoints)
   {
      Print("Signal ignored because spread is too wide. spread_points=", CurrentSpreadPoints());
      return;
   }

   if(long_signal)
      PlaceLongSetup(signal_i, signal_time, high_chrono, low_chrono);

   if(short_signal && CanOpenNewTrade())
      PlaceShortSetup(signal_i, signal_time, high_chrono, low_chrono, close_chrono);
}

//+------------------------------------------------------------------+
//| Place Buy Stop from long setup                                    |
//+------------------------------------------------------------------+
void PlaceLongSetup(
   const int signal_i,
   const datetime signal_time,
   const double &high_chrono[],
   const double &low_chrono[]
)
{
   double entry_base = (LongEntryMode == SAR_VALUE) ? PsarValues[signal_i] : high_chrono[signal_i];
   double entry = NormalizePrice(entry_base + BuyStopOffsetPoints * StrategyPointValue);
   double sl = NormalizePrice(entry - AtrShortValues[signal_i] * AtrSlMultiplier);
   double tp = NormalizePrice(entry + AtrLongValues[signal_i] * AtrTpMultiplier);
   double volume = CalcVolume(entry, sl);

   if(volume <= 0.0)
   {
      Print("Long setup skipped: invalid volume.");
      return;
   }

   if(!StopsAreValid(true, entry, sl, tp))
   {
      Print("Long setup skipped: stop levels are too close for broker rules.");
      return;
   }

   if(DrawSignals)
      DrawTradeSignal("LONG", signal_time, true, entry, sl, tp,
                      low_chrono[signal_i] - SignalArrowOffsetPoints * _Point);

   if(!AllowTrading)
   {
      Print("Long setup visualized only. AllowTrading=false");
      return;
   }

   datetime expiration = TimeCurrent() + PendingOrderExpiryBars * PeriodSeconds(_Period);
   bool ok = Trade.BuyStop(volume, entry, _Symbol, sl, tp, ORDER_TIME_SPECIFIED,
                           expiration, "XAU asymmetric long buy stop");

   if(!ok)
   {
      Print("BuyStop with expiration failed. retcode=", Trade.ResultRetcode(),
            " ", Trade.ResultRetcodeDescription(), ". Retrying GTC.");
      ok = Trade.BuyStop(volume, entry, _Symbol, sl, tp, ORDER_TIME_GTC,
                         0, "XAU asymmetric long buy stop");
   }

   if(ok)
      Print("Long Buy Stop placed. volume=", DoubleToString(volume, 2),
            " entry=", DoubleToString(entry, _Digits),
            " sl=", DoubleToString(sl, _Digits),
            " tp=", DoubleToString(tp, _Digits));
   else
      Print("Long Buy Stop failed. retcode=", Trade.ResultRetcode(),
            " ", Trade.ResultRetcodeDescription());
}

//+------------------------------------------------------------------+
//| Place market sell from short setup                                |
//+------------------------------------------------------------------+
void PlaceShortSetup(
   const int signal_i,
   const datetime signal_time,
   const double &high_chrono[],
   const double &low_chrono[],
   const double &close_chrono[]
)
{
   double reference_entry = NormalizePrice(close_chrono[signal_i]);
   double sl = NormalizePrice(reference_entry + AtrShortValues[signal_i] * AtrSlMultiplier);
   double tp = NormalizePrice(reference_entry - AtrLongValues[signal_i] * AtrTpMultiplier);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double volume = CalcVolume(reference_entry, sl);

   if(volume <= 0.0)
   {
      Print("Short setup skipped: invalid volume.");
      return;
   }

   if(!StopsAreValid(false, bid, sl, tp))
   {
      Print("Short setup skipped: stop levels are too close for broker rules.");
      return;
   }

   if(DrawSignals)
      DrawTradeSignal("SHORT", signal_time, false, reference_entry, sl, tp,
                      high_chrono[signal_i] + SignalArrowOffsetPoints * _Point);

   if(!AllowTrading)
   {
      Print("Short setup visualized only. AllowTrading=false");
      return;
   }

   bool ok = Trade.Sell(volume, _Symbol, bid, sl, tp, "XAU asymmetric short market");
   if(ok)
      Print("Short market order sent. volume=", DoubleToString(volume, 2),
            " ref_entry=", DoubleToString(reference_entry, _Digits),
            " sl=", DoubleToString(sl, _Digits),
            " tp=", DoubleToString(tp, _Digits));
   else
      Print("Short market order failed. retcode=", Trade.ResultRetcode(),
            " ", Trade.ResultRetcodeDescription());
}

//+------------------------------------------------------------------+
//| Manage active position trailing stop                              |
//+------------------------------------------------------------------+
void ManageOpenPosition()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0 || !PositionSelectByTicket(ticket))
         continue;

      if(PositionGetString(POSITION_SYMBOL) != _Symbol ||
         PositionGetInteger(POSITION_MAGIC) != MagicNumber)
      {
         continue;
      }

      ENUM_POSITION_TYPE type = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
      double current_sl = PositionGetDouble(POSITION_SL);
      double current_tp = PositionGetDouble(POSITION_TP);

      if(type == POSITION_TYPE_BUY)
      {
         double atr_short = LatestClosedAtrShort();
         if(!IsValid(atr_short))
            continue;

         double low_bar = iLow(_Symbol, _Period, 1);
         double new_sl = NormalizePrice(low_bar - atr_short * AtrLongTrailMultiplier);
         if(current_sl <= 0.0 || new_sl > current_sl + _Point * 0.5)
            ModifyPositionStop(ticket, new_sl, current_tp);
      }
      else if(type == POSITION_TYPE_SELL)
      {
         double high_bar = iHigh(_Symbol, _Period, 1);
         double new_sl = NormalizePrice(high_bar + ShortFixedTrailPoints * StrategyPointValue);
         if(current_sl <= 0.0 || new_sl < current_sl - _Point * 0.5)
            ModifyPositionStop(ticket, new_sl, current_tp);
      }
   }
}

void ModifyPositionStop(const ulong ticket, const double sl, const double tp)
{
   if(!AllowTrading)
      return;

   if(!Trade.PositionModify(ticket, sl, tp))
      Print("PositionModify failed. ticket=", ticket,
            " retcode=", Trade.ResultRetcode(),
            " ", Trade.ResultRetcodeDescription());
}

//+------------------------------------------------------------------+
//| Pending order cleanup                                             |
//+------------------------------------------------------------------+
void CleanupExpiredPendingOrders()
{
   int expiry_seconds = PendingOrderExpiryBars * PeriodSeconds(_Period);
   if(expiry_seconds <= 0)
      return;

   datetime now = TimeCurrent();
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      ulong ticket = OrderGetTicket(i);
      if(ticket == 0 || !OrderSelect(ticket))
         continue;

      if(OrderGetString(ORDER_SYMBOL) != _Symbol ||
         OrderGetInteger(ORDER_MAGIC) != MagicNumber)
      {
         continue;
      }

      ENUM_ORDER_TYPE type = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);
      if(type != ORDER_TYPE_BUY_STOP)
         continue;

      datetime setup_time = (datetime)OrderGetInteger(ORDER_TIME_SETUP);
      if(setup_time > 0 && now > setup_time + expiry_seconds)
      {
         if(AllowTrading && Trade.OrderDelete(ticket))
            Print("Expired Buy Stop deleted. ticket=", ticket);
      }
   }
}

//+------------------------------------------------------------------+
//| Trading guards                                                    |
//+------------------------------------------------------------------+
bool CanOpenNewTrade()
{
   if(!AllowHedging && HasOpenPosition())
      return false;

   if(!AllowPyramiding && (HasOpenPosition() || HasPendingOrder()))
      return false;

   return true;
}

bool HasOpenPosition()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0 || !PositionSelectByTicket(ticket))
         continue;

      if(PositionGetString(POSITION_SYMBOL) == _Symbol &&
         PositionGetInteger(POSITION_MAGIC) == MagicNumber)
      {
         return true;
      }
   }
   return false;
}

bool HasPendingOrder()
{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      ulong ticket = OrderGetTicket(i);
      if(ticket == 0 || !OrderSelect(ticket))
         continue;

      if(OrderGetString(ORDER_SYMBOL) == _Symbol &&
         OrderGetInteger(ORDER_MAGIC) == MagicNumber)
      {
         return true;
      }
   }
   return false;
}

int CurrentSpreadPoints()
{
   long spread = 0;
   if(SymbolInfoInteger(_Symbol, SYMBOL_SPREAD, spread))
      return (int)spread;
   return 0;
}

bool StopsAreValid(const bool is_buy, const double entry, const double sl, const double tp)
{
   int stops_level = (int)SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL);
   double min_distance = stops_level * _Point;
   if(min_distance <= 0.0)
      return true;

   if(is_buy)
      return (entry - sl >= min_distance && tp - entry >= min_distance);

   return (sl - entry >= min_distance && entry - tp >= min_distance);
}

//+------------------------------------------------------------------+
//| Position sizing                                                   |
//+------------------------------------------------------------------+
double CalcVolume(const double entry, const double sl)
{
   if(!UseRiskPercent)
      return NormalizeVolume(FixedLotSize);

   double stop_distance = MathAbs(entry - sl);
   if(stop_distance <= 0.0)
      return 0.0;

   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   double risk_money = equity * RiskPerTradePct / 100.0;
   double tick_size = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double tick_value = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);

   if(tick_size <= 0.0 || tick_value <= 0.0)
      return NormalizeVolume(FixedLotSize);

   double loss_per_lot = (stop_distance / tick_size) * tick_value;
   if(loss_per_lot <= 0.0)
      return 0.0;

   return NormalizeVolume(risk_money / loss_per_lot);
}

double NormalizeVolume(const double volume)
{
   double symbol_min = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double symbol_max = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double symbol_step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);

   double min_lot = MathMax(MinLotSize, symbol_min);
   double max_lot = MathMin(MaxLotSize, symbol_max);
   double step = (symbol_step > 0.0) ? symbol_step : 0.01;

   double clipped = MathMax(min_lot, MathMin(max_lot, volume));
   double normalized = MathFloor(clipped / step) * step;
   int volume_digits = VolumeDigits(step);
   return NormalizeDouble(MathMax(min_lot, normalized), volume_digits);
}

int VolumeDigits(const double step)
{
   if(step >= 1.0)
      return 0;

   int digits = 0;
   double value = step;
   while(value < 1.0 && digits < 8)
   {
      value *= 10.0;
      digits++;
   }
   return digits;
}

//+------------------------------------------------------------------+
//| News filter                                                       |
//+------------------------------------------------------------------+
bool IsNewsBlocked(const datetime ts)
{
   if(!UseNewsFilter)
      return false;

   MqlDateTime dt;
   TimeToStruct(ts, dt);
   if(dt.day_of_week != NewsWeekday)
      return false;

   int start_min = ParseHourMinute(NewsStartTime);
   int end_min = ParseHourMinute(NewsEndTime);
   if(start_min < 0 || end_min < 0)
      return false;

   int now_min = dt.hour * 60 + dt.min;
   if(start_min <= end_min)
      return (now_min >= start_min && now_min <= end_min);

   return (now_min >= start_min || now_min <= end_min);
}

int ParseHourMinute(const string text)
{
   string parts[];
   int count = StringSplit(text, ':', parts);
   if(count != 2)
      return -1;

   int hour = (int)StringToInteger(parts[0]);
   int minute = (int)StringToInteger(parts[1]);
   if(hour < 0 || hour > 23 || minute < 0 || minute > 59)
      return -1;

   return hour * 60 + minute;
}

//+------------------------------------------------------------------+
//| Latest closed ATR for trailing                                    |
//+------------------------------------------------------------------+
double LatestClosedAtrShort()
{
   int bars_to_copy = MathMax(AtrShortPeriod + 20, 100);
   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   int copied = CopyRates(_Symbol, _Period, 0, bars_to_copy, rates);
   if(copied < AtrShortPeriod + 3)
      return EMPTY_VALUE;

   double high_chrono[];
   double low_chrono[];
   double close_chrono[];
   double atr[];
   ArrayResize(high_chrono, copied);
   ArrayResize(low_chrono, copied);
   ArrayResize(close_chrono, copied);
   ArrayResize(atr, copied);
   ArraySetAsSeries(high_chrono, false);
   ArraySetAsSeries(low_chrono, false);
   ArraySetAsSeries(close_chrono, false);
   ArraySetAsSeries(atr, false);

   for(int i = 0; i < copied; i++)
   {
      int src = copied - 1 - i;
      high_chrono[i] = rates[src].high;
      low_chrono[i] = rates[src].low;
      close_chrono[i] = rates[src].close;
   }

   CalcProjectAtr(high_chrono, low_chrono, close_chrono, copied, AtrShortPeriod, atr);
   return atr[copied - 2];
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
//| Chart objects                                                     |
//+------------------------------------------------------------------+
void DrawTradeSignal(
   const string prefix,
   const datetime signal_time,
   const bool is_long,
   const double entry,
   const double sl,
   const double tp,
   const double arrow_price
)
{
   string base = "XAU_ASYM_" + prefix + "_" + IntegerToString((long)signal_time);
   color arrow_color = is_long ? clrLimeGreen : clrTomato;
   int arrow_code = is_long ? 233 : 234;

   ObjectCreate(0, base + "_ARROW", OBJ_ARROW, 0, signal_time, arrow_price);
   ObjectSetInteger(0, base + "_ARROW", OBJPROP_COLOR, arrow_color);
   ObjectSetInteger(0, base + "_ARROW", OBJPROP_ARROWCODE, arrow_code);
   ObjectSetInteger(0, base + "_ARROW", OBJPROP_WIDTH, 2);

   int bars = (LevelLineBars > 0) ? LevelLineBars : PendingOrderExpiryBars;
   bars = MathMax(1, bars);
   datetime end_time = signal_time + bars * PeriodSeconds(_Period);

   DrawLevelLine(base + "_ENTRY", signal_time, end_time, entry, clrDodgerBlue, STYLE_DOT);
   DrawLevelLine(base + "_SL", signal_time, end_time, sl, clrRed, STYLE_SOLID);
   DrawLevelLine(base + "_TP", signal_time, end_time, tp, clrLime, STYLE_SOLID);
}

void DrawBlockedSignal(
   const datetime signal_time,
   const bool is_long,
   const double high_price,
   const double low_price
)
{
   string base = "XAU_ASYM_BLOCKED_" + IntegerToString((long)signal_time);
   double price = is_long ? low_price - SignalArrowOffsetPoints * _Point
                          : high_price + SignalArrowOffsetPoints * _Point;
   ObjectCreate(0, base, OBJ_ARROW, 0, signal_time, price);
   ObjectSetInteger(0, base, OBJPROP_COLOR, clrSilver);
   ObjectSetInteger(0, base, OBJPROP_ARROWCODE, is_long ? 233 : 234);
   ObjectSetInteger(0, base, OBJPROP_WIDTH, 1);
}

void UpdateSarAndAtrDisplay(const MqlRates &rates[], const int copied)
{
   if(DrawProjectSar)
      DrawProjectSarDots(rates, copied);

   if(DrawAtrPanel)
      DrawAtrInfoPanel(copied);
}

void DrawProjectSarDots(const MqlRates &rates[], const int copied)
{
   int max_bars = MathMin(SarHistoryBars, copied - 1);
   if(max_bars <= 0)
      return;

   string prefix = "XAU_ASYM_SAR_";
   datetime oldest_visible = rates[max_bars].time;

   for(int obj = ObjectsTotal(0, 0, -1) - 1; obj >= 0; obj--)
   {
      string name = ObjectName(0, obj, 0, -1);
      if(StringFind(name, prefix) != 0)
         continue;

      datetime obj_time = SarObjectTime(name, prefix);
      if(obj_time < oldest_visible)
         ObjectDelete(0, name);
   }

   for(int series_shift = max_bars; series_shift >= 1; series_shift--)
   {
      int chrono_i = copied - 1 - series_shift;
      if(chrono_i < 0 || chrono_i >= copied || !IsValid(PsarValues[chrono_i]))
         continue;

      string name = prefix + IntegerToString((long)rates[series_shift].time);
      if(ObjectFind(0, name) < 0)
         ObjectCreate(0, name, OBJ_ARROW, 0, rates[series_shift].time, PsarValues[chrono_i]);
      else
         ObjectMove(0, name, 0, rates[series_shift].time, PsarValues[chrono_i]);

      bool bearish = (PsarValues[chrono_i] > rates[series_shift].high);
      ObjectSetInteger(0, name, OBJPROP_ARROWCODE, 159);
      ObjectSetInteger(0, name, OBJPROP_COLOR, bearish ? clrTomato : clrDeepSkyBlue);
      ObjectSetInteger(0, name, OBJPROP_WIDTH, 1);
      ObjectSetInteger(0, name, OBJPROP_BACK, false);
   }
}

datetime SarObjectTime(const string name, const string prefix)
{
   string raw = StringSubstr(name, StringLen(prefix));
   return (datetime)StringToInteger(raw);
}

void DrawAtrInfoPanel(const int copied)
{
   int latest_closed = copied - 2;
   if(latest_closed < 0 ||
      !IsValid(AtrShortValues[latest_closed]) ||
      !IsValid(AtrLongValues[latest_closed]))
   {
      return;
   }

   double atr_short = AtrShortValues[latest_closed];
   double atr_long = AtrLongValues[latest_closed];
   double sl_distance = atr_short * AtrSlMultiplier;
   double tp_distance = atr_long * AtrTpMultiplier;

   string name = "XAU_ASYM_ATR_PANEL";
   string text = StringFormat("Project SAR/ATR\nATR(%d): %.2f\nATR(%d): %.2f\nSL dist: %.2f\nTP dist: %.2f",
                              AtrShortPeriod,
                              atr_short,
                              AtrLongPeriod,
                              atr_long,
                              sl_distance,
                              tp_distance);

   if(ObjectFind(0, name) < 0)
      ObjectCreate(0, name, OBJ_LABEL, 0, 0, 0);

   ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_RIGHT_UPPER);
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 12);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, 24);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clrWhite);
   ObjectSetInteger(0, name, OBJPROP_FONTSIZE, 10);
   ObjectSetString(0, name, OBJPROP_FONT, "Consolas");
   ObjectSetString(0, name, OBJPROP_TEXT, text);
}

void DrawLevelLine(
   const string name,
   const datetime start_time,
   const datetime end_time,
   const double price,
   const color line_color,
   const ENUM_LINE_STYLE style
)
{
   ObjectCreate(0, name, OBJ_TREND, 0, start_time, price, end_time, price);
   ObjectSetInteger(0, name, OBJPROP_COLOR, line_color);
   ObjectSetInteger(0, name, OBJPROP_STYLE, style);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, 1);
   ObjectSetInteger(0, name, OBJPROP_RAY_RIGHT, false);
   ObjectSetInteger(0, name, OBJPROP_BACK, false);
}

void DeleteObjectsByPrefix(const string prefix)
{
   for(int obj = ObjectsTotal(0, 0, -1) - 1; obj >= 0; obj--)
   {
      string name = ObjectName(0, obj, 0, -1);
      if(StringFind(name, prefix) == 0)
         ObjectDelete(0, name);
   }
}

//+------------------------------------------------------------------+
//| Helpers                                                           |
//+------------------------------------------------------------------+
double NormalizePrice(const double price)
{
   double tick_size = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   if(tick_size <= 0.0)
      return NormalizeDouble(price, _Digits);

   return NormalizeDouble(MathRound(price / tick_size) * tick_size, _Digits);
}

bool IsValid(const double value)
{
   return (value != EMPTY_VALUE && MathIsValidNumber(value));
}
