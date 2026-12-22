import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

from .transform import WOETransformer, Combiner
from .glm import BinomialGLM
from .utils import to_ndarray, bin_by_splits, save_json, read_json
from .utils import is_aggregated_target, expand_data
from .utils.mixin import RulesMixin, BinsMixin


NUMBER_EMPTY = -9999999
NUMBER_INF = 1e10
FACTOR_EMPTY = 'MISSING'
FACTOR_UNKNOWN = 'UNKNOWN'


def _build_numeric_expression(split_points, scores, nan_score=None):
    """Build a nested if-else expression for ExpressionTransformer.

    Args:
        split_points (ndarray): split point values
        scores (ndarray): scores array, length = len(split_points) + 1
        nan_score (float|None): score for NaN values

    Returns:
        str: expression string for ExpressionTransformer
    """
    n_splits = len(split_points)

    if n_splits == 0:
        s = str(float(scores[0]))
        if nan_score is not None:
            return f'{nan_score} if pandas.isnull(X[0]) else {s}'
        return s

    parts = []
    closing = ''

    if nan_score is not None:
        parts.append(f'{nan_score} if pandas.isnull(X[0])')

    for i in range(n_splits + 1):
        score = float(scores[i])
        if i == 0:
            if parts:
                parts.append(f' else ({score} if X[0] < {split_points[i]}')
                closing += ')'
            else:
                parts.append(f'{score} if X[0] < {split_points[i]}')
        elif i == n_splits:
            parts.append(f' else {score}')
        else:
            parts.append(f' else ({score} if X[0] < {split_points[i]}')
            closing += ')'

    parts.append(closing)
    return ''.join(parts)



class ScoreCard(BaseEstimator, RulesMixin, BinsMixin):
    def __init__(self, pdo = 60, rate = 2, base_odds = 35, base_score = 750,
        card = None, combiner = {}, transer = None, estimator = 'auto',
        cov_type = 'nonrobust', scale = None, groups = None, **kwargs):
        """

        Args:
            combiner (toad.Combiner)
            transer (toad.WOETransformer)
            estimator (str): estimator used to fit the weights of WOE
                * ``'auto'`` - `BinomialGLM` for an aggregated `(Y1, Y2)`
                  target, `LogisticRegression` otherwise (default)
                * ``'glm'``  - always the strict binomial GLM, which gives
                  exact standard errors and p-values
                * ``'lr'``   - always `sklearn.LogisticRegression`
            cov_type (str): covariance type of the binomial GLM, use
                ``'HC0'``/``'HC1'``/``'HC2'``/``'HC3'``/``'cluster'`` when the
                data is over-dispersed
            scale (str|None): extra dispersion correction of the GLM,
                ``'X2'`` uses Pearson chi-square / df, ``'dev'`` uses deviance
            groups (array-like): cluster labels required by ``'cluster'``
        """
        self.pdo = pdo
        self.rate = rate
        self.base_odds = base_odds
        self.base_score = base_score

        self.factor = pdo / np.log(rate)
        self.offset = base_score - self.factor * np.log(base_odds)

        self._combiner = combiner
        self.transer = transer
        self.estimator = estimator

        # `BaseEstimator.get_params` reflects the signature of `__init__`, so
        # every declared argument has to survive as an attribute of that name
        self.cov_type = cov_type
        self.scale = scale
        self.groups = groups

        self._lr_kwargs = dict(kwargs)
        self._glm_kwargs = dict(
            cov_type = cov_type,
            scale = scale,
            groups = groups,
        )
        self.model = LogisticRegression(**kwargs)

        self._feature_names = None
        # keep track of median-effect of each feature during fit(), as `self.base_effect`
        # for reason-calculation later during predict()
        self.base_effect = None

        self.card = card
        if card is not None:
            # self.generate_card(card = card)
            import warnings
            warnings.warn(
                """`ScoreCard(card = {.....})` will be deprecated soon,
                    use `ScoreCard().load({.....})` instead!
                """,
                DeprecationWarning,
            )

            self.load(card)
        
    @property
    def coef_(self):
        """ coef of LR model
        """
        return self.model.coef_[0]
    
    @property
    def intercept_(self):
        return self.model.intercept_[0]
    
    @property
    def n_features_(self):
        return (self.coef_ != 0).sum()
    
    @property
    def features_(self):
        if not self._feature_names:
            self._feature_names = list(self.rules.keys())
        
        return self._feature_names
    
    @property
    def combiner(self):
        if not self._combiner:
            # generate a new combiner if not exists
            rules = {}
            for key in self.rules:
                rules[key] = self.rules[key]['bins']
            
            self._combiner = Combiner().load(rules)
        
        return self._combiner


    def _balanced_weight(self, y, weight):
        """fold `class_weight` into `sample_weight`

        the 2-row representation of an aggregated target always has the same
        number of `0` and `1` rows, so `sklearn` would compute a wrong
        `class_weight='balanced'`. `total` / `bad` are used instead.
        """
        total_bad = weight[y == 1].sum()
        total_good = weight[y == 0].sum()
        n = total_bad + total_good

        w_bad = n / (2 * total_bad) if total_bad > 0 else 1.
        w_good = n / (2 * total_good) if total_good > 0 else 1.

        return weight * np.where(y == 1, w_bad, w_good)

    def _resolve_model(self, aggregated):
        """pick the estimator according to `self.estimator` and the target form

        an aggregated `(Y1, Y2)` target defaults to the strict binomial GLM:
        it fits the binomial form directly (no row expansion) and reports
        exact standard errors / p-values, which `sklearn.LogisticRegression`
        cannot provide for weighted data.
        """
        if self.estimator == 'auto':
            use_glm = aggregated
        elif self.estimator == 'glm':
            use_glm = True
        elif self.estimator == 'lr':
            use_glm = False
        else:
            raise ValueError(
                "`estimator` must be one of 'auto', 'glm', 'lr', "
                "got '{}'".format(self.estimator)
            )

        if not use_glm:
            if isinstance(self.model, BinomialGLM):
                self.model = LogisticRegression(**self._lr_kwargs)
            return self.model

        if isinstance(self.model, BinomialGLM):
            return self.model

        if self._lr_kwargs:
            import warnings
            warnings.warn(
                "`estimator='glm'` ignores `LogisticRegression` kwargs {}, "
                "the binomial GLM has no regularization term.".format(
                    sorted(self._lr_kwargs.keys())
                )
            )

        self.model = BinomialGLM(
            fit_intercept = True,
            **self._glm_kwargs
        )
        return self.model


    def fit(self, X, y):
        """
        Args:
            X (2D DataFrame)
            Y (array-like): 0/1 target, or the aggregated `(Y1, Y2)` target
                where `Y1` is the total count of samples and `Y2` is the count
                of bad samples
        """
        self._feature_names = X.columns.tolist()

        for f in self.features_:
            if f not in self.transer:
                raise Exception('column \'{f}\' is not in transer'.format(f = f))

        aggregated = is_aggregated_target(y)
        model = self._resolve_model(aggregated)

        if isinstance(model, BinomialGLM):
            # the GLM consumes `(Y1, Y2)` directly - no row expansion at all
            X_fit = X
            model.fit(X_fit, y)
        elif aggregated:
            # expand `(Y1, Y2)` back to per-sample rows when it fits in memory,
            # otherwise fall back to the 2-row + `sample_weight` representation.
            # both give the same MLE for the logistic regression
            X_fit, y_fit, weight = expand_data(X, y, mode = 'auto')

            class_weight = getattr(self.model, 'class_weight', None)
            if weight is not None and class_weight is not None:
                weight = self._balanced_weight(y_fit, weight)
                # class_weight has been folded into sample_weight
                self.model.set_params(class_weight = None)

            self.model.fit(X_fit, y_fit, sample_weight = weight)
            self.model.set_params(class_weight = class_weight)
        else:
            X_fit = X
            self.model.fit(X, y)

        self.rules = self._generate_rules()

        # keep sub_score-median of each feature, as `base_effect` for reason-calculation
        sub_score = self.woe_to_score(X_fit)
        self.base_effect = pd.Series(
            np.median(sub_score, axis=0),
            index = self.features_
        )

        return self

    def summary(self):
        """statistic summary of the fitted weights

        only available when the estimator is the binomial GLM
        (see `ScoreCard(estimator = 'glm')`).

        Returns:
            DataFrame: index is `[intercept, features...]`, columns are
                ``coef`` / ``std_err`` / ``z`` / ``p_value`` / confidence interval
        """
        if not isinstance(self.model, BinomialGLM):
            raise AttributeError(
                "`summary()` requires the binomial GLM estimator, "
                "please use `ScoreCard(estimator = 'glm')`"
            )

        return self.model.summary()

    def test_overdispersion(self):
        """过度离散检验，仅在使用 binomial GLM 时可用

        Returns:
            dict: 见 `toad.glm.BinomialGLM.test_overdispersion`
        """
        if not isinstance(self.model, BinomialGLM):
            raise AttributeError(
                "`test_overdispersion()` requires the binomial GLM estimator, "
                "please use `ScoreCard(estimator = 'glm')`"
            )

        return self.model.test_overdispersion()

    def calibration_report(self, X, y, n_bins = 10):
        """calibration report of `predict_proba` on an aggregated target

        Args:
            X (DataFrame): features (raw values, not WOE)
            y (array-like): aggregated `(Y1, Y2)` target
            n_bins (int): number of groups split by predicted probability

        Returns:
            DataFrame: predicted vs actual bad rate by group
        """
        from .utils.target import normalize_target

        total, bad = normalize_target(y)
        proba = self.predict_proba(X)[:, 1]

        # group rows by the quantile of predicted probability
        order = np.argsort(proba)
        ranks = np.empty(len(proba), dtype = int)
        ranks[order] = np.minimum(
            (np.arange(len(proba)) * n_bins) // max(len(proba), 1),
            n_bins - 1,
        )

        rows = []
        for b in range(n_bins):
            mask = ranks == b
            if not mask.any():
                continue

            t = total[mask].sum()
            # both sides are exposure-weighted: sum(Y1 * p) / sum(Y1)
            rows.append({
                'bin': b,
                'size': int(t),
                'pred_proba': float(np.sum(total[mask] * proba[mask]) / t) if t > 0 else np.nan,
                'actual_badrate': float(bad[mask].sum() / t) if t > 0 else np.nan,
            })

        report = pd.DataFrame(rows)
        report['diff'] = report['pred_proba'] - report['actual_badrate']

        return report

    def predict(self, X, **kwargs):
        """predict score
        Args:
            X (2D-DataFrame|dict): X to predict
            return_sub (Bool): if need to return sub score of each feature
            default (str|number): default sub score for unknown feature, `min`(default), `max`

        Returns:
            array-like: predicted score
            DataFrame|dict: sub score for each feature
        """
        if isinstance(X, pd.DataFrame):
            X = X[self.features_]
        
        bins = self.combiner.transform(X)
        res = self.bin_to_score(bins, **kwargs)
        return res

    def get_reason(self, X, base_effect = None, threshold_score = None, keep = 3):
        """
        calculate top-effect-of-features as reasons

        Args:
            X (2D DataFrame): X to find reason
            base_effect (Series): base effect score of each feature 
            threshold_score (float): threshold to find top k most important features,
                show the highest top k features when prediction score > threshold
                and show the lowest top k when prediction score <= threshold
                default is the sum of `base_effect` score
            keep(int): top k most important reasons to keep, default `3`
        
        Returns:
            DataFrame: top k most important reasons for each feature
        """

        # use the memory during `fit()` by default
        if base_effect is None:
            base_effect = self.base_effect
        
        # use zero-vector if scorecard doesn't have `base_effect`
        if base_effect is None:  
            base_effect = pd.Series(0, index = self.features_)
        
        # set default threshold score
        if threshold_score is None:
            threshold_score = np.sum(base_effect.values)

        # get score and sub scores
        score, sub = self.predict(X, return_sub = True)

        bias = sub - base_effect
        # find direction for each row, `-1` means keep high bias, `1` keeps low bias
        direction = 1 - 2 * (score > threshold_score).reshape(-1, 1).astype(np.uint8)

        # sort by bias and keep top k columns
        idx = np.argsort(direction * bias.values, axis = -1)[:,:keep]
        # get effect data by sorted index
        effect_bias = np.take_along_axis(sub.values, idx, axis = -1)
        effect_values = np.take_along_axis(X[self.features_].values, idx, axis = -1)
        effect_feats = np.take(self.features_, idx)

        # merge effect data into a DataFrame
        effect_matrix = np.dstack((effect_feats.T, effect_bias.T, effect_values.T))
        cols = pd.MultiIndex.from_product(
            [[f"top{i}" for i in range(1, keep+1)], ['feats', 'bias', 'value']]
        )
        reason = pd.DataFrame(
            np.hstack(effect_matrix),
            columns = cols,
        )

        return reason


    def bin_to_score(self, bins, return_sub = False, default = 'min'):
        """predict score from bins
        """
        score = 0
        res = bins.copy()
        for col, rule in self.rules.items():
            s_map = rule['scores']
            b = bins[col]

            # set default value for empty group
            default_value = default
            if default == 'min':
                default_value = np.min(s_map)
            elif default == 'max':
                default_value = np.max(s_map)
            elif isinstance(default, str):
                raise ValueError(f'default `{default}` is not valid, only support `min`, `max` or number')
            
            # append default value to the end of score map
            s_map = np.append(s_map, default_value)

            # # set default group to min score
            # if np.isscalar(b):
            #     b = np.argmin(s_map) if b == self.EMPTY_BIN else b
            # else:
            #     b[b == self.EMPTY_BIN] = np.argmin(s_map)

            # replace score
            res[col] = s_map[b]
            score += s_map[b]

        if return_sub:
            return score, res
        else:
            return score


    def predict_proba(self, X):
        """predict probability

        Args:
            X (2D array-like): X to predict
        
        Returns:
            2d array: probability of all classes
        """
        proba = self.score_to_proba(self.predict(X))
        return np.stack((1 - proba, proba), axis=1)
    

    def _generate_rules(self):
        if not self._check_rules(self.combiner, self.transer):
            raise Exception('generate failed')
        
        rules = {}

        for idx, key in enumerate(self.features_):
            weight = self.coef_[idx]

            if weight == 0:
                continue
            
            woe = self.transer[key]['woe']
            
            rules[key] = {
                'bins': self.combiner[key],
                'woes': woe,
                'weight': weight,
                'scores': self.woe_to_score(woe, weight = weight),
            }
        
        return rules


    def _check_rules(self, combiner, transer):
        for col in self.features_:
            if col not in combiner:
                raise Exception('column \'{col}\' is not in combiner'.format(col = col))
            
            if col not in transer:
                raise Exception('column \'{col}\' is not in transer'.format(col = col))

            l_c = len(combiner[col])
            l_t = len(transer[col]['woe'])

            if l_c == 0:
                continue

            if np.issubdtype(combiner[col].dtype, np.number):
                if l_c != l_t - 1:
                    raise Exception('column \'{col}\' is not matched, assert {l_t} bins but given {l_c}'.format(col = col, l_t = l_t, l_c = l_c + 1))
            else:
                if l_c != l_t:
                    raise Exception('column \'{col}\' is not matched, assert {l_t} bins but given {l_c}'.format(col = col, l_t = l_t, l_c = l_c))

        return True


    def proba_to_score(self, prob):
        """covert probability to score
        
        odds = (1 - prob) / prob
        score = factor * log(odds) * offset
        """
        return self.factor * (np.log(1 - prob) - np.log(prob)) + self.offset
    

    def score_to_proba(self, score):
        """covert score to probability

        Returns:
            array-like|float: the probability of `1`
        """
        return 1 / (np.e ** ((score - self.offset) / self.factor) + 1)


    def woe_to_score(self, woe, weight = None):
        """calculate score by woe
        """
        woe = to_ndarray(woe)

        if weight is None:
            weight = self.coef_

        b = self.offset - self.factor * self.intercept_
        s = -self.factor * weight * woe

        # drop score whose weight is 0
        mask = 1
        if isinstance(weight, np.ndarray):
            mask = (weight != 0).astype(int)

        return (s + b / self.n_features_) * mask


    def _parse_rule(self, rule, **kwargs):
        bins = self.parse_bins(list(rule.keys()))
        scores = np.array(list(rule.values()))

        return {
            'bins': bins,
            'scores': scores,
        }
    
    def _format_rule(self, rule, decimal = 2, **kwargs):
        bins = self.format_bins(rule['bins'])
        scores = np.around(rule['scores'], decimals = decimal).tolist()
        
        return dict(zip(bins, scores))


    def after_load(self, rules):
        """after load card
        """
        # reset combiner
        self._combiner = {}

    def after_export(self, card, to_frame = False, to_json = None, to_csv = None, **kwargs):
        """generate a scorecard object

        Args:
            to_frame (bool): return DataFrame of card
            to_json (str|IOBase): io to write json file
            to_csv (filepath|IOBase): file to write csv

        Returns:
            dict
        """
        if to_json is not None:
            save_json(card, to_json)

        if to_frame or to_csv is not None:
            rows = list()
            for name in card:
                for value, score in card[name].items():
                    rows.append({
                        'name': name,
                        'value': value,
                        'score': score,
                    })

            card = pd.DataFrame(rows)


        if to_csv is not None:
            return card.to_csv(to_csv)

        return card


    def card2pmml(self, pmml_path='scorecard.pmml', debug=False):
        """Export scorecard to PMML format.

        Args:
            pmml_path (str): path to write the PMML file
            debug (bool): if True, print debug info from sklearn2pmml

        Requires:
            pip install toad[pmml]  (sklearn2pmml >= 0.80, sklearn-pandas >= 2.0)
            Java 11+ runtime
        """
        if not self.rules:
            raise RuntimeError(
                "No scorecard rules found. Call fit() or load() before card2pmml()."
            )

        try:
            from sklearn_pandas import DataFrameMapper
            from sklearn.linear_model import LinearRegression
            from sklearn2pmml import sklearn2pmml, PMMLPipeline
            from sklearn2pmml.preprocessing import LookupTransformer, ExpressionTransformer
        except ImportError as e:
            raise ImportError(
                "card2pmml requires 'sklearn2pmml' and 'sklearn-pandas'. "
                "Install them with: pip install toad[pmml]"
            ) from e

        mapper = []
        for var, rule in self.rules.items():
            bins = rule['bins']
            scores = rule['scores']

            if not np.issubdtype(bins.dtype, np.number):
                # Categorical feature
                mapping = {}
                default_value = 0.0
                for group, score in zip(bins, scores):
                    score_f = float(score)
                    if isinstance(group, str) and group == self.ELSE_GROUP:
                        default_value = score_f
                    elif isinstance(group, (list, np.ndarray)):
                        for val in group:
                            mapping[val] = score_f
                    else:
                        mapping[group] = score_f
                mapper.append((
                    [var],
                    LookupTransformer(mapping=mapping, default_value=default_value),
                ))
            else:
                # Numeric feature
                has_nan = len(bins) > 0 and np.isnan(bins[-1])
                if has_nan:
                    split_points = bins[:-1]
                    split_scores = scores[:-1]
                    nan_score = float(scores[-1])
                else:
                    split_points = bins
                    split_scores = scores
                    nan_score = None

                expression = _build_numeric_expression(
                    split_points, split_scores, nan_score,
                )
                mapper.append(([var], ExpressionTransformer(expression)))

        scorecard_mapper = DataFrameMapper(mapper, df_out=True)

        feature_names = list(self.rules.keys())
        n_features = len(feature_names)
        lr = LinearRegression(fit_intercept=False)
        lr.coef_ = np.ones(n_features)
        lr.intercept_ = 0.0
        lr.n_features_in_ = n_features
        lr.feature_names_in_ = np.array(feature_names)

        pipeline = PMMLPipeline([
            ('preprocessing', scorecard_mapper),
            ('scorecard', lr),
        ])
        sklearn2pmml(pipeline, pmml_path, with_repr=True, debug=debug)


    def _generate_testing_frame(self, maps, size = 'max', mishap = True, gap = 1e-2):
        """
        Args:
            maps (dict): map of values or splits to generate frame
            size (int|str): size of frame. 'max' (default), 'lcm'
            mishap (bool): is need to add mishap patch to test frame
            gap (float): size of gap for testing border

        Returns:
            DataFrame
        """
        number_patch = np.array([NUMBER_EMPTY, NUMBER_INF])
        factor_patch = np.array([FACTOR_EMPTY, FACTOR_UNKNOWN])

        values = []
        cols = []
        for k, v in maps.items():
            is_number = isinstance(v[0], (int, float))
            if is_number:
                v = np.array(v)
                items = np.concatenate((v, v - gap))
                patch = number_patch
            else:
                v = np.array(v, dtype = object)
                # remove else group
                mask = np.argwhere(v == self.ELSE_GROUP)
                if mask.size > 0:
                    v = np.delete(v, mask)

                items = np.concatenate(v)
                patch = factor_patch

            if mishap:
                # add patch to items
                items = np.concatenate((items, patch))

            cols.append(k)
            values.append(np.unique(items))

        # calculate length of values in each columns
        lens = [len(x) for x in values]

        # get size
        if isinstance(size, str):
            if size == 'lcm':
                size = np.lcm.reduce(lens)
            else:
                size = np.max(lens)

        stacks = dict()
        for i in range(len(cols)):
            l = lens[i]
            # generate indexes of value in column
            ix = np.arange(size) % l
            stacks[cols[i]] = values[i][ix]

        return pd.DataFrame(stacks)

    def testing_frame(self, **kwargs):
        """get testing frame with score

        Returns:
            DataFrame: testing frame with score
        """
        maps = self.combiner.export()

        frame = self._generate_testing_frame(maps, **kwargs)
        frame['score'] = self.predict(frame)

        return frame
