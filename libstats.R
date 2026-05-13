# -------------------------
#
# libstats.R: an R script for analyzing and visualizing library reference desk data.
#
# Authors:
#   Summer Mengarelli, librariansummer@nd.edu
#   Helen Cawley, hcawley@nd.edu
#
# Last modified: 20260513
#
# -------------------------

## First, loading in all the packages we will need:
library(tidyverse)
library(lubridate)
library(topicmodels)
library(tidytext)
library(textdata)
library(tm)
library(textstem)
library(stringr)
library(ggmosaic)
library(hrbrthemes)
library(cowplot)
library(DT)

## Loading in our Ask Us desk data 
all_data <- read.csv("./example_data.csv")

## RUNNING A SENTIMENT ANALYSIS -------------------------
comments <- all_data %>% select(Timestamp, Topic) # isolating the timestamp and topics

# Load in the stop words
data("stop_words")

comments <- comments %>%
  mutate(Timestamp = mdy_hm(Timestamp)) %>%
  mutate(time_bin = floor_date(Timestamp, "week")) # convert Timestamp to format lubridate can use and bin time by week

tidy_comments <- comments %>%
  group_by(time_bin) %>%
  ungroup() %>%
  unnest_tokens(word, Topic) %>%
  anti_join(stop_words, by = "word") # remove stop words

comments_sent <- tidy_comments %>%
  inner_join(get_sentiments("bing")) %>% # using the Bing sentiment lexicon
  count(time_bin, sentiment, sort = TRUE) %>%
  ungroup()

comments_wide <- comments_sent %>%
  pivot_wider(names_from = sentiment, values_from = n, values_fill = 0)

comments_wide <- comments_wide %>%
  mutate(
    total = positive + negative,
    sentiment_score = (positive - negative) / total
  )


### Visualizing sentiment score with dotted horizontal line at 0
ggplot(comments_wide, aes(x = time_bin, y = sentiment_score)) +
  geom_line(color = "gray30", alpha = .7) + 
  geom_smooth(method = "loess", se = FALSE, color = "#3b8d61ff", linewidth = .8) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "black") + 
  labs(title = "Ask Us Desk Interactions Weekly Relative Sentiment",
       x = " ",
       y = "Sentiment Score") +
  theme_classic() +
  theme(plot.title = element_text(hjust = 0.5))


## RUNNING AN LDA TOPIC MODEL -------------------------
comments <- all_data %>% select(Timestamp, Topic)

# Tokenize, lemmatize, remove stop words
tidy_comments <- comments %>%
  unnest_tokens(word, Topic) %>% # tokenize
  mutate(word = lemmatize_words(word)) %>% # lemmatize
  anti_join(stop_words, by = "word") # remove stop words using the same stop word dictionary as before

# Create our custom stop words list (add or change these!) and remove them
stops <- c("notre", "dame", "student", "library", "patron", "lose", "question", "specific", 
           "https", "heavy", "duty", "read", 
           "page", "job", "log", "trouble", "pick", 
           "pick", "machine", "numb", "hesburgh", "information", "university", "contact")

tidy_comments <- tidy_comments %>% filter(!(word %in% stops))

# Format our data as a DocumentTermMatrix (tracks which words appear in which "document," or comment)
dtm_comments <- tidy_comments %>%
  count(Timestamp, word) %>%
  cast_dtm(Timestamp, word, n)

# And run our model!! This may take a few moments; wait until the red stop sign disappears below
lda_comments <- LDA(dtm_comments, k = 7, control = list(seed = 500)) # Rerun with different k values if needed

### Looking at results -------------------------

# Pull out the topics and assign them to the variable "topics"
topics <- tidy(lda_comments, matrix = "beta")

# Pull out just the top 10 words that make up each topic
top_terms <- topics %>%
  group_by(topic) %>%
  top_n(10, beta) %>%
  ungroup() %>%
  arrange(topic, -beta)

# Plot those top 10 terms
pres_col <- c("#18637bff", "#165751ff", "#3b8d61ff", "#94bf6eff", "#ddd1b9ff", "#fbe297ff", "#193c5aff") # custom color palette; can change

top_terms %>%
  mutate(term = reorder_within(term, beta, topic)) %>%
  ggplot(aes(term, beta, fill = factor(topic))) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~ topic, scales = "free", ncol = 4) +
  coord_flip() +
  scale_x_reordered() +
  scale_fill_manual(values = pres_col) + 
  theme_minimal()

# Create a matrix of the topics and their gammas for each comment
doc_topics <- tidy(lda_comments, matrix = "gamma")

# Only keep the top (i.e., most dominant) topic for each row of our data
top_doc_topics <- doc_topics %>%
  group_by(document) %>%
  top_n(1, gamma) %>%
  mutate(topic = as.factor(topic))

# Create a row that lists all the top 10 words for each topic, so we can see them later
top_terms_per_topic <- top_terms %>%
  group_by(topic) %>%
  summarise(top_terms = str_c(term, collapse = ", ")) %>%  mutate(topic = as.factor(topic))

# Join dominant topic with its list of top 10 words
top_doc_topics <- top_doc_topics %>%
  left_join(top_terms_per_topic, by = "topic") %>%
  rename(Timestamp = document)

# AND FINALLY, join the dominant topic with the original data, saving all this information to a csv file
with_topics <- left_join(all_data, top_doc_topics, by = "Timestamp")
write.csv(with_topics, "./all_data_with_topics.csv")

# And we can look at the dominant topics alongside the actual data
with_topics$dom <- case_when(
  as.character(with_topics$dominant_topic) == "1" ~ "Accounts",
  as.character(with_topics$dominant_topic) == "2" ~ "Online Access",
  as.character(with_topics$dominant_topic) == "3" ~ "Circulation",
  as.character(with_topics$dominant_topic) == "4" ~ "Location",
  as.character(with_topics$dominant_topic) == "5" ~ "Technology",
  as.character(with_topics$dominant_topic) == "6" ~ "Research",
  TRUE ~ "FAQs"
)

with_topics %>%
  select(dom, Topic) %>%
  sample_n(100) %>%
  datatable() # using DT package


## ANIMATING RELATIONSHIP BETWEEN DOMINANT TOPIC AND MONTH (ANIMATED LINE GRAPH)

# We create new rows for the month, day, year, and year/month of each question, pulling out of the Timestamp column
with_topics <- with_topics %>% mutate(datestamp = gsub(" .*$", "", Timestamp)) %>%
  mutate(datestamp = mdy(datestamp)) %>%
  mutate(mo = month(datestamp),
         da = day(datestamp),
         ye = year(datestamp),
         yemo = floor_date(datestamp, unit = "month"))

# We group the data by year/month and by dominant topic
topic_line <- with_topics %>%
  group_by(yemo, dom) %>%
  summarise(count = n(), .groups = "drop") %>%
  filter(!is.na(dom)) %>%
  mutate(yemo = as.Date(yemo))


# Create the visualization, a line graph of each topic through time
p <- ggplot(topic_line, aes(x = yemo, y = count, color = as.factor(dom), group = dom)) +
  geom_line(linewidth = 1, alpha = .8) +
  geom_point() +
  labs(
    title = "Topic Frequency",
    x = " ", y = "Count",
    color = "Topic"
  ) +
  theme_few() + # theme from ggthemes package
  scale_color_manual(values = pres_col) +
  theme(plot.title = element_text(hjust = 0.5)) +
  transition_reveal(yemo) +
  ease_aes("linear") +
  scale_x_date(
    breaks = seq(
      from = as.Date("2021-09-01"), 
      to   = max(topic_line$yemo),
      by   = "6 months"
    ),
    date_labels = "%m/%Y"
  )

# Animate the visualization
anim <- animate(p, width = 1200, height = 500) # using gganimate
# And save as a gif
anim_save("topics.gif", anim)


## VISUALIZING RELATIONSHIP BETWEEN PATRON AFFILIATION AND CONTACT TYPE (STACKED BAR CHART)

patron_contact <- with_topics %>%
  group_by(Patron.Type, Contact.Type) %>%
  filter(!(Contact.Type %in% rm)) %>%
  summarise(count = n()) %>%
  group_by(Patron.Type) %>%
  mutate(prop = count / sum(count)) 

prop_col <- c("#18637bff", "#ddd1b9ff", "#94bf6eff", "#165751ff", "#fbe297ff", "#193c5aff")

ggplot(patron_contact, aes(x = Patron.Type, y = prop, fill = as.factor(Contact.Type))) +
  geom_bar(stat = "identity") +
  scale_fill_manual(values = prop_col) +
  labs(
    title = "Stacked Bar Chart: Proportions of Contact Type by Patron Affiliation",
    x = "Patron Affiliation", y = " ",
    fill = "Contact Type"
  ) +
  theme_minimal_hgrid() + # from cowplot package
  theme(plot.title = element_text(hjust = 0.5))

## VISUALIZING RELATIONSHIP BETWEEN INTERACTION DURATION AND CONTACT TYPE (STACKED BAR CHART)

with_topics$Duration <- factor(with_topics$Duration, levels = c("0-5 Minutes", "5-10 Minutes", 
                                                                "10-15 Minutes", "15+ Minutes"))

Duration_contact <- with_topics %>%
  group_by(Total.Interaction.Time, Contact.Type) %>%
  filter(!(Contact.Type %in% rm)) %>%
  summarise(count = n()) %>%
  group_by(Total.Interaction.Time) %>%
  mutate(prop = count / sum(count))

ggplot(Duration_contact, aes(x = Total.Interaction.Time, y = prop, fill = as.factor(Contact.Type))) +
  geom_bar(stat = "identity") +
  labs(
    title = "Stacked Bar Chart: Proportions of Contact Type by Duration",
    x = " ", y = " ",
    fill = "Contact Type"
  ) +
  scale_fill_manual(values = prop_col) + # same color scheme as previous graph
  theme_minimal_hgrid() +
  theme(plot.title = element_text(hjust = 0.5))

## VISUALIZING RELATIONSHIP BETWEEN TOPIC AND CONTACT TYPE (MOSAIC PLOT)

moplot <- with_topics %>% filter(!is.na(dominant_topic)) %>%
  moplot$dominant_topic <- factor(moplot$dominant_topic, levels = 1:7)

moplot$dominant_topic <- case_when(
  as.character(moplot$dominant_topic) == "1" ~ "Accounts",
  as.character(moplot$dominant_topic) == "2" ~ "Online Access",
  as.character(moplot$dominant_topic) == "3" ~ "Circulation",
  as.character(moplot$dominant_topic) == "4" ~ "Location",
  as.character(moplot$dominant_topic) == "5" ~ "Technology",
  as.character(moplot$dominant_topic) == "6" ~ "Research",
  TRUE ~ "FAQs"
)

ggplot(data = moplot) +
  geom_mosaic(aes(x = product(Contact.Type, dominant_topic), fill = Contact.Type)) + # using ggmosaic
  scale_fill_manual(values = prop_col) +
  theme_ipsum() + # from the hrbrthemes package
  labs(x = NULL, y = NULL , fill = "Contact Type", title = "Mosaic Plot: Topics by Contact Type") +
  theme(
    axis.title.x = element_blank(),
    axis.title.y = element_blank()
  ) +
  theme(plot.title = element_text(hjust = 0.5))

## RUNNING AND VISUALIZING CHI SQUARED TEST FOR PATRON AFFILIATIONA AND TOPIC (HEATMAP)

tab <- table(moplot$Patron.Type, moplot$dominant_topic) # isolating patron affiliation and topic
chi <- chisq.test(tab) # running chi squared test
res <- as.data.frame(chi$stdres) # extracting residuals
colnames(res) <- c("Patron.Type", "Dominant.Topic", "Residual")

ggplot(res, aes(Dominant.Topic, Patron.Type, fill = Residual)) +
  geom_tile(color = "white") +
  geom_text(aes(label = round(Residual, 1))) +
  scale_fill_gradient2(low = "#fbe297ff", mid = "white", high = "#165751ff", midpoint = 0) +
  labs(x = " ", y = " ", title = "Residuals Heatmap: Topics by Patron Affiliation") +
  theme_hc() + # from the ggthemes package
  theme(plot.title = element_text(hjust = 0.5))

# -------------------------
#
# The end! 
# Please email librariansummer@nd.edu with any questions or to help modify this for your needs.
#
# -------------------------